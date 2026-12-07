// RUN: llvm-tblgen -gen-intrinsic-feature-checks \
// RUN:   -intrinsic-feature-prefix=test -intrinsic-feature-namespace=TestTarget \
// RUN:   -I %p/../../include %s | FileCheck %s

// Index selects both a predicate case and an implied-feature bitset.
// Guards with the same predicate and implied features share the index,
// even when they have different diagnostic names.
// CHECK: static constexpr unsigned TestTargetIntrinsicGuardIndices[] = {
// CHECK-NEXT:   0, // int_test_implied
// CHECK-NEXT:   1, // int_test_implied_again
// CHECK-NEXT:   2, // int_test_plain
// CHECK-NEXT:   3, // int_test_z_conditional
// CHECK-NEXT: };
// CHECK: static constexpr FeatureBitset TestTargetIntrinsicImpliedFeatureBits[] = {
// CHECK-NEXT:   {TestTarget::FeatureOther},
// CHECK-NEXT:   {},
// CHECK-NEXT:   {TestTarget::FeatureOther},
// CHECK-NEXT: };
// CHECK: static constexpr IntrinsicFeatureGuard TestTargetIntrinsicFeatureGuards[] = {
// CHECK-NEXT:   {0, 1, "example", 0, 0},
// CHECK-NEXT:   {1, 1, "example", 0, 1},
// CHECK-NEXT:   {2, 1, "example", 1, 0},
// CHECK-NEXT:   {3, 1, "example", 2, 0},
// CHECK-NEXT: };
// CHECK: bool checkGuardPredicate(
// CHECK: switch (Guard.Index) {
// CHECK-NEXT:     case 0:
// CHECK-NEXT:       return (true);
// CHECK-NEXT:     case 1:
// CHECK-NEXT:       return (true);
// CHECK-NEXT:     case 2:
// CHECK-NEXT:       return (ST.Enabled);
// CHECK-NEXT:     default: return false;

include "llvm/IR/Intrinsics.td"
include "llvm/Target/TargetSubtarget.td"

def FeatureExample : SubtargetFeature<"example", "Example", "true", "">;
def FeatureOther : SubtargetFeature<"other", "Other", "true", "">;

class ImpliedGuard<string features, string name = "">
    : FeatureGuard<features, name> {
  let ImpliedFeatures = "other";
}

class ConditionalImpliedGuard<string features> : ImpliedGuard<features> {
  let Predicate = [{ST.Enabled}];
}

let TargetPrefix = "test" in {
  def int_test_plain : GuardedDefaultIntrinsic<[], [], [IntrNoMem]> {
    let TargetGuards = [GuardedVariant<[FeatureGuard<"example">]>];
  }
  def int_test_implied : GuardedDefaultIntrinsic<[], [], [IntrNoMem]> {
    let TargetGuards = [GuardedVariant<[ImpliedGuard<"example">]>];
  }
  def int_test_implied_again : GuardedDefaultIntrinsic<[], [], [IntrNoMem]> {
    let TargetGuards = [GuardedVariant<[ImpliedGuard<"example", "custom">]>];
  }
  def int_test_z_conditional : GuardedDefaultIntrinsic<[], [], [IntrNoMem]> {
    let TargetGuards = [GuardedVariant<[ConditionalImpliedGuard<"example">]>];
  }
}
