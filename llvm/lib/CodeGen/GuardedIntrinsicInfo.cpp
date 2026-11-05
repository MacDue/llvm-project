//===- GuardedIntrinsicInfo.cpp - Target Intrinsic availability -----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/CodeGen/GuardedIntrinsicInfo.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/CodeGen/TargetSubtargetInfo.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/IR/DerivedTypes.h"
#include "llvm/IR/IntrinsicInst.h"
#include <cassert>

using namespace llvm;

FunctionType *GuardedIntrinsicInfo::getFunctionType(
    LLVMContext &Context, Intrinsic::ID IID,
    const IntrinsicFeatureVariant &Variant) const {
  assert(
      (Variant.NumOverloadTypesToCheck > 0 || !Intrinsic::isOverloaded(IID)) &&
      "No concrete type for variant");
  SmallVector<Type *, 4> Types;
  for (OverloadTypeID ID : getOverloadTypes(Variant))
    Types.push_back(ID == MVT::iPTR ? PointerType::get(Context, 0)
                                    : EVT(ID).getTypeForEVT(Context));
  return Intrinsic::getType(Context, IID, Types);
}

IntrinsicGuardCheckResult
GuardedIntrinsicInfo::checkGuard(const IntrinsicFeatureGuard &Guard,
                                 const TargetSubtargetInfo &STI) const {
  if (!checkGuardPredicate(Guard, STI))
    return IntrinsicGuardCheckResult::Inactive;
  FeatureBitset Available = STI.getFeatureBits() | getImpliedFeatures(Guard);
  for (const FeatureBitset &Required : getAlternatives(Guard))
    if ((Available & Required) == Required)
      return IntrinsicGuardCheckResult::Available;
  return IntrinsicGuardCheckResult::MissingFeatures;
}

bool GuardedIntrinsicInfo::isVariantAvailable(
    const IntrinsicFeatureVariant &Variant,
    const TargetSubtargetInfo &STI) const {
  bool HasActiveGuard = false;
  for (unsigned I = 0; I < Variant.NumGuards; ++I)
    switch (checkGuard(getGuard(Variant, I), STI)) {
    case IntrinsicGuardCheckResult::Inactive:
      break;
    case IntrinsicGuardCheckResult::MissingFeatures:
      return false;
    case IntrinsicGuardCheckResult::Available:
      HasActiveGuard = true;
      break;
    }
  return HasActiveGuard;
}

GuardedIntrinsicInfo::CheckResult
GuardedIntrinsicInfo::checkIntrinsic(const IntrinsicInst &II,
                                     const TargetSubtargetInfo &STI) const {
  CheckResult Result;
  Result.FailedMode = getDefaultModeName(STI);
  ArrayRef<IntrinsicFeatureVariant> Variants = getVariants(II.getIntrinsicID());
  if (Variants.empty())
    return Result;
  Result.HasGuards = true;

  for (const IntrinsicFeatureVariant &V : Variants) {
    if (Intrinsic::isOverloaded(II.getIntrinsicID()) &&
        !matchesSignature(
            II, getFunctionType(II.getContext(), II.getIntrinsicID(), V)))
      continue;
    Result.FoundSignature = true;
    if (isVariantAvailable(V, STI)) {
      Result.Valid = true;
      break;
    }
    for (unsigned I = 0; I < V.NumGuards; ++I) {
      const IntrinsicFeatureGuard &Guard = getGuard(V, I);
      if (checkGuard(Guard, STI) ==
          IntrinsicGuardCheckResult::MissingFeatures) {
        Result.Failed = &Guard;
        Result.FailedMode = getGuardModeName(I);
      }
    }
  }
  return Result;
}

bool GuardedIntrinsicInfo::matchesSignature(const IntrinsicInst &II,
                                            FunctionType *Expected) const {
  FunctionType *Actual = II.getFunctionType();
  if (Actual->getNumParams() != Expected->getNumParams() ||
      Actual->isVarArg() != Expected->isVarArg())
    return false;
  const DataLayout &DL = II.getDataLayout();
  if (!matchesType(Actual->getReturnType(), Expected->getReturnType(), DL))
    return false;
  for (unsigned I = 0; I < Actual->getNumParams(); ++I)
    if (!matchesType(Actual->getParamType(I), Expected->getParamType(I), DL))
      return false;
  return true;
}
