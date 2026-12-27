// Copyright 2026 OptAI UG (haftungsbeschraenkt)
// SPDX-License-Identifier: Apache-2.0

#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAGraphsC10Utils.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/library.h>
#include <torch/version.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <torch/csrc/distributed/c10d/ProcessGroup.hpp>
#include <tuple>
#include <vector>

namespace py = pybind11;

namespace {
using Group = c10d::ProcessGroup;
using Result =
    std::tuple<std::string, std::string, std::string, std::optional<float>>;

std::atomic<int> pending{0};
constexpr int maxPending = 256;

struct StreamEvents {
  at::cuda::CUDAEvent start{cudaEventDefault}, end{cudaEventDefault};
};

struct Launch {
  Result result;
  bool resolved = false;
  c10::intrusive_ptr<c10d::Work> work;
  std::unique_ptr<StreamEvents> events;

  Launch(const std::string& op, const std::string& phase)
      : result(op, phase, "nccl", std::nullopt) {
    ++pending;
  }

  ~Launch() {
    if (!resolved) --pending;
  }

  bool poll() {
    if (resolved) return true;
    try {
      if (work || events) {
        if (work ? !work->isCompleted() : !events->end.query()) return false;
        float ms = work ? work->getDuration()
                        : events->start.elapsed_time(events->end);
        if (std::isfinite(ms) && ms >= 0) std::get<3>(result) = ms;
      }
    } catch (const std::exception&) {
      // Timing is optional. Leave the duration missing on error.
    }
    work.reset();
    events.reset();
    --pending;
    resolved = true;
    return true;
  }
};

struct Batch;
std::mutex captureMutex;
std::weak_ptr<Batch> current;
c10::weak_intrusive_ptr<Group> lastGroup{c10::intrusive_ptr<Group>()};

// Weak references never extend an aborted or dropped step's lifetime.
// Only the sampler polls, either on an early wake or during a regular tick.
std::vector<std::weak_ptr<Launch>> waiting;

void pollPending() {
  std::vector<std::weak_ptr<Launch>> local;
  {
    std::lock_guard<std::mutex> lock(captureMutex);
    local.swap(waiting);
  }
  local.erase(std::remove_if(local.begin(), local.end(),
                             [](const auto& ref) {
                               auto launch = ref.lock();
                               return !launch || launch->poll();
                             }),
              local.end());
  if (!local.empty()) {
    std::lock_guard<std::mutex> lock(captureMutex);
    waiting.insert(waiting.end(), local.begin(), local.end());
  }
}

struct Batch : std::enable_shared_from_this<Batch> {
  explicit Batch(int64_t step) : step(step) {}
  const int64_t step;
  std::optional<std::string> phase;
  std::vector<std::shared_ptr<Launch>> launches;
  int dropped = 0;

  void setPhase(std::optional<std::string> next) {
    std::lock_guard<std::mutex> lock(captureMutex);
    phase = std::move(next);
    if (phase)
      current = shared_from_this();
    else
      current.reset();
  }

  // A regular tick or final flush may arrive before the next early poll.
  std::optional<std::vector<Result>> resolve() {
    bool ready = true;
    for (auto& launch : launches) ready &= launch->poll();
    if (!ready) return std::nullopt;
    std::vector<Result> results;
    results.reserve(launches.size());
    for (auto& launch : launches) results.push_back(std::move(launch->result));
    return results;
  }
};

// Keep the originating batch and phase across redispatch. The training
// loop and autograd workers may run on different threads.
struct Observer final : c10::OperatorKernel {
  std::string operation;
  int groupIndex, asyncIndex;
  Observer(std::string op, int group, int async)
      : operation(std::move(op)), groupIndex(group), asyncIndex(async) {}

  void operator()(const c10::OperatorHandle& op, c10::DispatchKeySet keys,
                  c10::Stack* stack) {
    std::shared_ptr<Batch> batch;
    std::shared_ptr<Launch> launch;
    if (keys.has(c10::DispatchKey::CUDA)) {
      try {
        std::lock_guard<std::mutex> lock(captureMutex);
        batch = current.lock();
        if (batch && c10::cuda::currentStreamCaptureStatusMayInitCtx() ==
                         c10::cuda::CaptureStatus::None) {
          if (pending >= maxPending) {
            ++batch->dropped;
          } else {
            // A boxed stack can also contain values below the arguments.
            const auto offset = stack->size() - op.schema().arguments().size();
            auto group = stack->at(offset + groupIndex).toCustomClass<Group>();
            if (lastGroup.lock() != group) {
              group->enableCollectivesTiming();
              lastGroup = group;
            }
            launch = std::make_shared<Launch>(operation, *batch->phase);
            if (asyncIndex >= 0 && !stack->at(offset + asyncIndex).toBool()) {
              launch->events = std::make_unique<StreamEvents>();
              launch->events->start.record();
            }
          }
        }
      } catch (const std::exception&) {
        launch.reset();
      }
    }

    // No Python callback or capture lock around the actual collective.
    op.redispatchBoxed(keys.remove(c10::DispatchKey::BackendSelect), stack);
    if (!launch) return;
    std::lock_guard<std::mutex> lock(captureMutex);
    if (!batch->phase) return;
    try {
      launch->work = stack->back().toCustomClass<c10d::Work>();
      if (!launch->work && launch->events) {
        launch->events->end.record();
        std::get<2>(launch->result) = "current_stream";
      }
      if (waiting.size() < maxPending) waiting.emplace_back(launch);
      batch->launches.push_back(std::move(launch));
    } catch (const std::exception&) {
      ++batch->dropped;
    }
  }
};

struct Library {
  torch::Library lib{torch::Library::IMPL, "c10d",
                     c10::DispatchKey::BackendSelect, __FILE__, __LINE__};

  void observe(const std::string& name, const std::string& operation,
               int groupIndex, int asyncIndex) {
    lib.impl(name.c_str(), torch::CppFunction::makeFromBoxedFunctor(
                               std::make_unique<Observer>(operation, groupIndex,
                                                          asyncIndex)));
  }
};
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.attr("torch_version") = TORCH_VERSION;
  py::class_<Library>(m, "Library")
      .def(py::init<>())
      .def("observe", &Library::observe);
  py::class_<Batch, std::shared_ptr<Batch>>(m, "Batch")
      .def(py::init<int64_t>())
      .def_readonly("step", &Batch::step)
      .def_readonly("dropped", &Batch::dropped)
      .def_property(
          "phase", [](const Batch& b) { return b.phase; }, &Batch::setPhase)
      .def_property_readonly("count",
                             [](const Batch& b) { return b.launches.size(); })
      .def_static("poll_pending", &pollPending,
                  py::call_guard<py::gil_scoped_release>())
      .def("resolve", &Batch::resolve);
}
