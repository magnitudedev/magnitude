import {
  CandidateInspectionSchema,
  CandidateVersionSchema,
  HuggingFaceFormModelIdSchema,
  HuggingFaceRecommendedVersionSchema,
  HuggingFaceSearchResultSchema,
  LocalInferenceAcceleratorSchema,
  LocalInferenceHardwareSchema,
  LocalInferenceMemoryDomainSchema,
  LocalModelAcquisitionStateSchema,
  LocalModelDoesNotFitAssessmentSchema,
  LocalModelFitsAssessmentSchema,
  LocalModelMemorySchema,
  LocalModelSchema,
  LocalModelServingStateSchema,
  LocalModelUnsupportedAssessmentSchema,
  ModelInstallationSchema,
  ModelInstanceAllocationSchema,
  ModelLoadDeviceSchema,
  ModelLoadPlanSchema,
  ModelMeshPlacementSchema,
  ModelOptimizationProgressSchema,
  ModelResidencySchema,
  ModelStoppingAllocationSchema,
  ModelStreamingStatusSchema,
  StreamingHostStatusSchema,
  StreamingTierStatusSchema,
  UnsupportedReasonSchema,
} from "@magnitudedev/sdk"
import { Schema, Struct } from "effect"

/*
 * `--json` documents carry the product facts the text form shows,
 * never the service's internal identities: assessment and environment IDs, memory-domain,
 * accelerator and device identities, or managed paths and file ownership.
 * Recommendation documents also carry no acquisition or residency state. These schemas mirror the
 * protocol's without those fields; encoding a protocol value through them drops the fields, so
 * callers pass protocol values unchanged.
 */

const optional = <A, I>(schema: Schema.Schema<A, I, never>) => Schema.optionalWith(schema, { as: "Option", exact: true })

const MemoryJsonSchema = Schema.Struct(Struct.pick(LocalModelMemorySchema.from.fields, "totalRequiredBytes", "requiredSystemMemoryBytes", "breakdown"))

const MeshPlacementJsonSchema = Schema.Struct(Struct.omit(ModelMeshPlacementSchema.fields, "devices"))
const PlacementJsonSchema = Schema.Struct({
  ...LocalModelFitsAssessmentSchema.fields.placement.fields,
  mesh: Schema.optional(MeshPlacementJsonSchema),
})

const FitsJsonSchema = Schema.Struct({
  ...Struct.omit(LocalModelFitsAssessmentSchema.fields, "assessmentId", "environmentId", "placement"),
  memory: MemoryJsonSchema,
  placement: PlacementJsonSchema,
})
const DoesNotFitJsonSchema = Schema.Struct(Struct.omit(
  LocalModelDoesNotFitAssessmentSchema.from.fields,
  "assessmentId",
  "environmentId",
  "memoryDomains",
  "limitingResource",
))
const UnsupportedJsonSchema = Schema.Struct(Struct.omit(LocalModelUnsupportedAssessmentSchema.fields, "environmentId"))

export const LocalModelAssessmentJsonSchema = Schema.Union(FitsJsonSchema, DoesNotFitJsonSchema, UnsupportedJsonSchema)

const LoadDeviceJsonSchema = Schema.Struct(Struct.omit(ModelLoadDeviceSchema.fields, "deviceId"))
const LoadPlanJsonSchema = Schema.Struct({
  ...ModelLoadPlanSchema.fields,
  device: LoadDeviceJsonSchema,
  devices: Schema.optional(Schema.Array(LoadDeviceJsonSchema)),
})
const StreamingJsonSchema = Schema.Struct({
  ...ModelStreamingStatusSchema.fields,
  tiers: Schema.Array(Schema.Struct(Struct.omit(StreamingTierStatusSchema.fields, "memoryDomainId"))),
  host: optional(Schema.Struct(Struct.omit(StreamingHostStatusSchema.fields, "memoryDomainId"))),
})
const AllocationJsonSchema = Schema.Struct({
  ...ModelInstanceAllocationSchema.fields,
  memoryDomains: Schema.Array(Schema.Struct(Struct.omit(ModelInstanceAllocationSchema.fields.memoryDomains.value.fields, "memoryDomainId"))),
  streaming: optional(StreamingJsonSchema),
})

const [stoppingPlanned, stoppingResident] = ModelStoppingAllocationSchema.members
const StoppingAllocationJsonSchema = Schema.Union(
  Schema.Struct({ ...stoppingPlanned.fields, allocation: optional(LoadPlanJsonSchema) }),
  Schema.Struct({ ...stoppingResident.fields, allocation: AllocationJsonSchema }),
)

const [unloaded, stopped, requested, loading, ready, stopping, residencyFailed] = ModelResidencySchema.members
const ResidencyJsonSchema = Schema.Union(
  unloaded,
  stopped,
  requested,
  Schema.Struct({ ...loading.fields, plannedAllocation: optional(LoadPlanJsonSchema) }),
  Schema.Struct({
    ...ready.fields,
    allocation: AllocationJsonSchema,
    device: LoadDeviceJsonSchema,
    devices: Schema.optional(Schema.Array(LoadDeviceJsonSchema)),
    mesh: Schema.optional(MeshPlacementJsonSchema),
  }),
  Schema.Struct({ ...stopping.fields, allocation: StoppingAllocationJsonSchema }),
  residencyFailed,
)

const InstallationJsonSchema = Schema.Struct(Struct.pick(ModelInstallationSchema.members[1].fields, "installedBytes"))
const InstalledJsonFields = { installation: InstallationJsonSchema, residencyState: ResidencyJsonSchema } as const
const OptimizationProgressJsonSchema = Schema.Struct({
  ...ModelOptimizationProgressSchema.from.fields,
  device: optional(LoadDeviceJsonSchema),
})

const [
  notInstalled,
  installing,
  installFailed,
  installed,
  updateAvailable,
  updating,
  updateFailed,
  optimizing,
  optimizationPending,
  removing,
  removeFailed,
  external,
  unavailable,
] = LocalModelAcquisitionStateSchema.members
const AcquisitionStateJsonSchema = Schema.Union(
  notInstalled,
  installing,
  installFailed,
  Schema.Struct({ ...installed.fields, ...InstalledJsonFields }),
  Schema.Struct({ ...updateAvailable.fields, ...InstalledJsonFields }),
  Schema.Struct({ ...updating.fields, ...InstalledJsonFields }),
  Schema.Struct({ ...updateFailed.fields, ...InstalledJsonFields }),
  Schema.Struct({ ...optimizing.fields, ...InstalledJsonFields, progress: OptimizationProgressJsonSchema }),
  Schema.Struct({ ...optimizationPending.fields, ...InstalledJsonFields }),
  Schema.Struct({ ...removing.fields, ...InstalledJsonFields }),
  Schema.Struct({ ...removeFailed.fields, ...InstalledJsonFields }),
  Schema.Struct({ ...external.fields, ...InstalledJsonFields }),
  Schema.Struct({ ...unavailable.fields, installation: InstallationJsonSchema }),
)

const [servingAssessing, servingFailed, servingAssessed] = LocalModelServingStateSchema.members
const ServingStateJsonSchema = Schema.Union(
  servingAssessing,
  servingFailed,
  Schema.Struct({ ...servingAssessed.fields, assessment: LocalModelAssessmentJsonSchema }),
)

/** A recommended Explore model as recommendation commands show it: curated and machine-specific evidence, nothing on disk. */
export const ExploreModelJsonSchema = Schema.Struct({
  ...Struct.omit(LocalModelSchema.from.fields, "acquisitionState", "servingState"),
  servingState: ServingStateJsonSchema,
})

export const LocalModelJsonSchema = Schema.Struct({
  ...Struct.omit(LocalModelSchema.from.fields, "acquisitionState", "servingState"),
  servingState: ServingStateJsonSchema,
  acquisitionState: AcquisitionStateJsonSchema,
})

export const LocalInferenceHardwareJsonSchema = Schema.Struct({
  ...Struct.omit(LocalInferenceHardwareSchema.from.fields, "activeDeviceId", "activeDeviceIds"),
  accelerators: Schema.Array(Schema.Struct({
    ...Struct.omit(LocalInferenceAcceleratorSchema.fields, "acceleratorId", "executors"),
    executors: Schema.Array(Schema.Struct(Struct.omit(LocalInferenceAcceleratorSchema.fields.executors.value.fields, "deviceId", "memoryDomainIds"))),
  })),
  memoryDomains: Schema.Array(Schema.Struct(Struct.omit(LocalInferenceMemoryDomainSchema.fields, "memoryDomainId", "physicalDeviceId"))),
})

const CandidateVersionJsonSchema = Schema.Struct({
  ...CandidateVersionSchema.fields,
  assessment: optional(LocalModelAssessmentJsonSchema),
})

export const CandidateInspectionJsonSchema = Schema.Struct({
  ...CandidateInspectionSchema.from.fields,
  versions: Schema.Array(CandidateVersionJsonSchema),
})

/** A page of search results, each with what its check found: a repository of drafters or projectors alone is left out. */
export const HuggingFaceSearchResponseJsonSchema = Schema.Struct({
  results: Schema.Array(Schema.Struct({
    ...HuggingFaceSearchResultSchema.fields,
    variantOf: optional(HuggingFaceFormModelIdSchema),
    unsupported: optional(Schema.NonEmptyArray(UnsupportedReasonSchema)),
    recommended: optional(Schema.Struct({
      ...HuggingFaceRecommendedVersionSchema.fields,
      assessment: LocalModelAssessmentJsonSchema,
    })),
  })),
  nextCursor: optional(Schema.String),
})
