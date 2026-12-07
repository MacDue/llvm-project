//===- IntrinsicFeatureEmitter.cpp - Intrinsic feature table --------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/TableGen/Error.h"
#include "llvm/TableGen/FeatureGuardParser.h"
#include "llvm/TableGen/GuardedIntrinsic.h"
#include "llvm/TableGen/Record.h"
#include "llvm/TableGen/StringToOffsetTable.h"
#include "llvm/TableGen/TableGenBackend.h"
#include <map>
#include <string>
#include <tuple>
#include <vector>

using namespace llvm;

namespace {

static cl::opt<std::string> IntrinsicFeaturePrefix(
    "intrinsic-feature-prefix",
    cl::desc("TargetPrefix of intrinsics whose feature checks are generated"),
    cl::value_desc("target prefix"));
static cl::opt<std::string> IntrinsicFeatureNamespace(
    "intrinsic-feature-namespace",
    cl::desc("C++ feature namespace and prefix for generated symbols"),
    cl::value_desc("namespace"));

// Translate guard spellings such as "sve" to SubtargetFeature record names
// such as "FeatureSVE", which the generated code uses as target enum values.
static FeatureGuardAlternatives
parseGuard(StringRef FeatureString,
           const std::map<std::string, std::string> &Features,
           const Record *Owner, StringRef TargetPrefix) {
  auto ErrorHandler = [&Owner](const Twine &Message) {
    PrintFatalError(Owner, Message);
  };

  FeatureGuardAlternatives Result;
  for (const RequiredFeatureSet &Names :
       FeatureGuardParser(FeatureString, ErrorHandler).parse()) {
    RequiredFeatureSet FeaturesInClause;
    for (const std::string &Name : Names) {
      auto It = Features.find(Name);
      if (It == Features.end())
        PrintFatalError(Owner, "unknown " + TargetPrefix +
                                   " feature in target guard: " + Name);
      FeaturesInClause.insert(It->second);
    }
    Result.insert(std::move(FeaturesInClause));
  }
  return Result;
}

static RequiredFeatureSet
parseImpliedFeatures(StringRef FeatureString,
                     const std::map<std::string, std::string> &Features,
                     const Record *Owner, StringRef TargetPrefix) {
  if (FeatureString.contains('|'))
    PrintFatalError(Owner, "implied features may not use '|'");
  FeatureGuardAlternatives Parsed =
      parseGuard(FeatureString, Features, Owner, TargetPrefix);
  assert(Parsed.size() <= 1 && "implied features must be a conjunction");
  return Parsed.empty() ? RequiredFeatureSet{} : *Parsed.begin();
}

// One unique feature guard. Its parsed clauses are alternatives:
// any clause can satisfy the guard, and each clause requires all its features.
// For example, IntrinsicsAArch64.td has:
//
//   let TargetGuards = [Variant<"sve,(sve2|sme)", "sme", I8_Overloads>] in {
//     ...
//   }
//
// The first feature expression has clauses requiring {sve, sve2} or {sve,
// sme}; the second has a clause requiring {sme}.
// The generated guard table refers to these clauses by offset and count.
struct GuardEntry {
  StringRef Name;
  StringRef RawGuardString;
  StringRef Predicate;
  FeatureGuardAlternatives ParsedGuardClauses;
  RequiredFeatureSet ParsedImpliedFeatures;
};

using GuardKey = std::tuple<StringRef, StringRef, StringRef, StringRef>;

// One TargetGuard variant of an intrinsic.
struct VariantEntry {
  // Overload types in intrinsic signature order; empty when the guard applies
  // to every signature or the intrinsic is not overloaded.
  std::vector<unsigned char> TypeEncoding;
  // Pointers to unique GuardEntry nodes, in TargetGuard order.
  std::vector<const GuardEntry *> Guards;
};

// Add a check for one TargetGuard variant. For overloaded variants, record the
// overload types; otherwise the check applies to all types. Reuse
// existing guards, parsing each new guard expression once.
static void addVariant(std::vector<VariantEntry> &Entries,
                       const Record *Intrinsic, const Record *Guard,
                       const ListInit *Overload,
                       const std::map<std::string, std::string> &Features,
                       StringRef Prefix,
                       std::map<GuardKey, GuardEntry> &GuardsByKey,
                       std::vector<const GuardEntry *> &GuardsInOrder) {
  auto GuardRecords = Guard->getValueAsListOfDefs("Guards");
  if (GuardRecords.empty())
    PrintFatalError(Guard, "intrinsic variant must have at least one guard");

  VariantEntry Entry;
  for (const Record *GuardRecord : GuardRecords) {
    StringRef Name = GuardRecord->getValueAsString("Name");
    StringRef RawGuardString = GuardRecord->getValueAsString("Features");
    StringRef Predicate = GuardRecord->getValueAsString("Predicate");
    StringRef ImpliedFeatures =
        GuardRecord->getValueAsString("ImpliedFeatures");
    auto [It, Inserted] = GuardsByKey.try_emplace(
        GuardKey(Name, RawGuardString, Predicate, ImpliedFeatures));
    if (Inserted) {
      It->second = {
          Name, RawGuardString, Predicate,
          parseGuard(RawGuardString, Features, GuardRecord, Prefix),
          parseImpliedFeatures(ImpliedFeatures, Features, GuardRecord, Prefix)};
      GuardsInOrder.push_back(&It->second);
    }
    Entry.Guards.push_back(&It->second);
  }

  // Record the overload types used to construct the intrinsic's signature.
  if (Overload) {
    auto Types = getGuardedOverloadTypes(Overload);
    unsigned Expected = Intrinsic->getValueAsDef("TypeInfo")
                            ->getValueAsListOfDefs("OverloadTypes")
                            .size();
    if (Types.size() != Expected)
      PrintFatalError(Guard, "wrong number of intrinsic overload types for " +
                                 Intrinsic->getName());
    for (const Record *T : Types) {
      auto Sig = T->getValueAsListOfInts("Sig");
      if (!T->getValueAsBit("IsConcrete") || Sig.empty())
        PrintFatalError(Guard, "intrinsic overload type must be concrete");
      for (int64_t Byte : Sig) {
        if (Byte < 0 || Byte > 255)
          PrintFatalError(T,
                          "intrinsic overload type has invalid IIT encoding");
        Entry.TypeEncoding.push_back(Byte);
      }
    }
  }

  Entries.push_back(std::move(Entry));
}

static void emitIntrinsicFeatureChecks(const RecordKeeper &Records,
                                       raw_ostream &OS) {
  StringRef Prefix = IntrinsicFeaturePrefix;
  StringRef Namespace = IntrinsicFeatureNamespace;

  if (Prefix.empty() || Namespace.empty())
    PrintFatalError(
        "-gen-intrinsic-feature-checks requires "
        "-intrinsic-feature-prefix and -intrinsic-feature-namespace");

  // Collate all the target's SubtargetFeatures in 'Features'.
  std::map<std::string, std::string> Features;
  for (const Record *R : Records.getAllDerivedDefinitions("SubtargetFeature")) {
    std::string Name = R->getValueAsString("Name").str();
    if (Name.empty())
      PrintFatalError(R, "Empty feature name for SubtargetFeature");
    if (!Features.emplace(Name, R->getName().str()).second)
      PrintFatalError(R, "duplicate subtarget feature: " + Name);
  }

  // Map nodes keep GuardEntry pointers stable as new guards are inserted.
  std::map<GuardKey, GuardEntry> GuardsByKey;
  std::vector<const GuardEntry *> GuardsInOrder;
  std::map<std::string, std::vector<VariantEntry>> Intrinsics;
  for (const Record *Intrinsic :
       Records.getAllDerivedDefinitions("GuardedIntrinsic")) {
    if (Intrinsic->getValueAsString("TargetPrefix") != Prefix)
      continue;
    if (!Intrinsic->getValueAsString("TargetFeatures").empty())
      PrintFatalError(Intrinsic,
                      "GuardedIntrinsic must not specify TargetFeatures; "
                      "use TargetGuards instead");
    auto TargetGuards = Intrinsic->getValueAsListOfDefs("TargetGuards");
    if (TargetGuards.empty())
      PrintFatalError(Intrinsic,
                      "intrinsic " + Intrinsic->getName() +
                          " must have at least one TargetGuard variant");
    auto &Entries = Intrinsics[Intrinsic->getName().str()];
    for (const GuardedIntrinsicVariant &V :
         collectGuardedIntrinsicVariants(Intrinsic)) {
      if (!V.OverloadTypes && TargetGuards.size() != 1)
        PrintFatalError(Intrinsic, "type-independent TargetGuard must be the "
                                   "intrinsic's only TargetGuard variant");
      addVariant(Entries, Intrinsic, V.Guard, V.OverloadTypes, Features, Prefix,
                 GuardsByKey, GuardsInOrder);
    }
  }

  OS << "// Generated by -gen-intrinsic-feature-checks.\n";
  OS << "namespace llvm {\n\n";
  OS << "static constexpr FeatureBitset " << Namespace
     << "IntrinsicFeatureClauses[] = {\n";
  for (const GuardEntry *G : GuardsInOrder)
    for (const RequiredFeatureSet &C : G->ParsedGuardClauses) {
      OS << "  {";
      interleaveComma(C, OS, [&](const std::string &Feature) {
        OS << Namespace << "::" << Feature;
      });
      OS << "},\n";
    }
  OS << "};\n\n";

  OS << "static constexpr unsigned char " << Namespace
     << "IntrinsicOverloadTypeEncodings[] = {\n";
  bool HasOverloadTypes = false;
  for (const auto &[Name, Entries] : Intrinsics)
    for (const VariantEntry &V : Entries) {
      OS << "  ";
      for (unsigned Byte : V.TypeEncoding) {
        OS << Byte << ", ";
        HasOverloadTypes = true;
      }
      OS << "// " << Name << "\n";
    }
  if (!HasOverloadTypes)
    OS << "  0,\n";
  OS << "};\n\n";

  OS << "static constexpr unsigned " << Namespace
     << "IntrinsicGuardIndices[] = {\n";
  std::map<const GuardEntry *, unsigned> GuardIndices;
  for (unsigned I = 0; I < GuardsInOrder.size(); ++I)
    GuardIndices.emplace(GuardsInOrder[I], I);
  for (const auto &[Name, Entries] : Intrinsics)
    for (const VariantEntry &V : Entries) {
      OS << "  ";
      interleaveComma(V.Guards, OS,
                      [&](const GuardEntry *G) { OS << GuardIndices.at(G); });
      OS << ", // " << Name << "\n";
    }
  OS << "};\n\n";

  // Keep predicate cases and implied feature bitsets at matching indices.
  std::map<std::pair<StringRef, RequiredFeatureSet>, unsigned> CheckIndices;
  std::vector<const GuardEntry *> ChecksInOrder;
  for (const GuardEntry *G : GuardsInOrder) {
    auto [It, Inserted] = CheckIndices.try_emplace(
        std::make_pair(G->Predicate, G->ParsedImpliedFeatures),
        ChecksInOrder.size());
    if (Inserted)
      ChecksInOrder.push_back(G);
  }
  OS << "static constexpr FeatureBitset " << Namespace
     << "IntrinsicImpliedFeatureBits[] = {\n";
  for (const GuardEntry *G : ChecksInOrder) {
    OS << "  {";
    interleaveComma(G->ParsedImpliedFeatures, OS,
                    [&](const std::string &Feature) {
                      OS << Namespace << "::" << Feature;
                    });
    OS << "},\n";
  }
  if (ChecksInOrder.empty())
    OS << "  {},\n";
  OS << "};\n";

  StringToOffsetTable GuardNames;
  for (const GuardEntry *G : GuardsInOrder)
    GuardNames.GetOrAddStringOffset(G->Name);
  GuardNames.EmitStringTableDef(OS, Namespace + "IntrinsicGuardNames");

  OS << "\nstatic constexpr IntrinsicFeatureGuard " << Namespace
     << "IntrinsicFeatureGuards[] = {\n";
  unsigned FirstClauseIndex = 0;
  for (const GuardEntry *G : GuardsInOrder) {
    unsigned Index =
        CheckIndices.at(std::make_pair(G->Predicate, G->ParsedImpliedFeatures));
    OS << "  {" << FirstClauseIndex << ", " << G->ParsedGuardClauses.size()
       << ", \"" << G->RawGuardString << "\", " << Index << ", "
       << *GuardNames.GetStringOffset(G->Name) << "},\n";
    FirstClauseIndex += G->ParsedGuardClauses.size();
  }
  OS << "};\n\n";

  OS << "static constexpr IntrinsicFeatureVariant " << Namespace
     << "IntrinsicVariants[] = {\n";
  unsigned FirstTypeByte = 0;
  unsigned FirstGuard = 0;
  for (const auto &[Name, Entries] : Intrinsics)
    for (const VariantEntry &V : Entries) {
      OS << "  {" << FirstTypeByte << ", " << V.TypeEncoding.size() << ", "
         << FirstGuard << ", " << V.Guards.size() << "}, // " << Name << "\n";
      FirstTypeByte += V.TypeEncoding.size();
      FirstGuard += V.Guards.size();
    }
  OS << "};\n\nstatic constexpr GuardedIntrinsicEntry " << Namespace
     << "IntrinsicEntries[] = {\n";
  unsigned FirstVariant = 0;
  for (const auto &[Name, Entries] : Intrinsics) {
    if (!StringRef(Name).starts_with("int_"))
      PrintFatalError("unexpected intrinsic record name: " + Name);
    OS << "  {Intrinsic::" << StringRef(Name).drop_front(4) << ", "
       << FirstVariant << ", " << Entries.size() << "},\n";
    FirstVariant += Entries.size();
  }
  OS << "};\n\n";
  OS << "class " << Namespace
     << "GuardedIntrinsicInfo : public GuardedIntrinsicInfo {\n"
     << "protected:\n"
     << "  bool checkGuardPredicate(\n"
     << "      const IntrinsicFeatureGuard &Guard,\n"
     << "      const TargetSubtargetInfo &STI) const override {\n"
     << "    const " << Namespace << "Subtarget &ST =\n"
     << "        static_cast<const " << Namespace << "Subtarget &>(STI);\n"
     << "    switch (Guard.Index) {\n";
  for (unsigned I = 0; I < ChecksInOrder.size(); ++I) {
    const GuardEntry *G = ChecksInOrder[I];
    OS << "    case " << I << ":\n"
       << "      return (" << G->Predicate << ");\n";
  }
  OS << "    default: return false;\n"
     << "    }\n"
     << "  }\n"
     << "public:\n"
     << "  " << Namespace << "GuardedIntrinsicInfo()\n"
     << "      : GuardedIntrinsicInfo(" << Namespace
     << "IntrinsicFeatureClauses, " << Namespace
     << "IntrinsicImpliedFeatureBits, " << Namespace
     << "IntrinsicOverloadTypeEncodings,\n"
     << "            " << Namespace << "IntrinsicGuardIndices, " << Namespace
     << "IntrinsicFeatureGuards,\n"
     << "            " << Namespace << "IntrinsicVariants, " << Namespace
     << "IntrinsicEntries, " << Namespace << "IntrinsicGuardNames) {}\n"
     << "  StringRef getTargetName() const override { return \"" << Namespace
     << "\"; }\n"
     << "};\n\n"
     << "} // namespace llvm\n";
}

static TableGen::Emitter::Opt
    X("gen-intrinsic-feature-checks", emitIntrinsicFeatureChecks,
      "Generate intrinsic feature checks from TargetGuards");

} // namespace
