#pragma once

/*
 * runtime/pipeline_descriptor.hpp
 *
 * Slim umbrella header re-exporting immutable CompiledPlanImage IR headers
 * under runtime/plan/, DSA publication (runtime/plan_publication.hpp), and
 * symmetric worker reconstruction (runtime/operator_factory.hpp).
 *
 * Operator-private mutable DSA shared payloads live in their respective
 * operators/ headers rather than in runtime/.
 */

#include "runtime/operator_factory.hpp"
#include "runtime/plan/compiled_plan_header.hpp"
#include "runtime/plan/event_spec.hpp"
#include "runtime/plan/operator_descriptor.hpp"
#include "runtime/plan/pipeline_spec.hpp"
#include "runtime/plan/runtime_filter_spec.hpp"
#include "runtime/plan_publication.hpp"
#include "runtime/runtime_filter_state.hpp"
#include "runtime/shared_channel_state.hpp"
