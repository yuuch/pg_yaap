#pragma once

extern "C" {
#include "postgres.h"
#include "nodes/parsenodes.h"
}

namespace yaap::postgres {

bool IsSelectiveIndexedOltpQuery(const Query *parse);

}  // namespace yaap::postgres
