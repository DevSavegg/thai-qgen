/**
 * Named types for the JSON API, taken from the generated OpenAPI schema
 * (schema.gen.ts, rebuilt by `npm run gen:api` from docs/api/openapi.yaml). Test fixtures use
 * `satisfies` these types, so the type checker catches drift from the contract.
 */
import type { components, operations, paths } from "./schema.gen";

type Schemas = components["schemas"];

export type { components, operations, paths };
export type Problem = Schemas["Problem"];
export type ProblemCode = Problem["code"];
export type Health = Schemas["Health"];
export type User = Schemas["User"];
export type SessionState = Schemas["SessionState"];
export type SignIn = Schemas["SignIn"];
export type SignedIn = Schemas["SignedIn"];
export type CodeCheck = Schemas["CodeCheck"];
export type ResetCodeCheck = Schemas["ResetCodeCheck"];
export type NewAccount = Schemas["NewAccount"];
export type PasswordReset = Schemas["PasswordReset"];
export type Account = Schemas["Account"];
export type PasswordChange = Schemas["PasswordChange"];
export type AdminUser = Schemas["AdminUser"];
export type AdminUserList = Schemas["AdminUserList"];
export type UserPatch = Schemas["UserPatch"];
export type PendingReset = Schemas["PendingReset"];
export type PendingResetList = Schemas["PendingResetList"];
export type Invite = Schemas["Invite"];
export type InviteCreate = Schemas["InviteCreate"];
export type InviteList = Schemas["InviteList"];
export type LimitRow = Schemas["LimitRow"];
export type LimitList = Schemas["LimitList"];
export type Meta = Schemas["Meta"];
export type Preset = Schemas["Preset"];
export type Choice = Schemas["Choice"];
export type ToneLabel = Schemas["ToneLabel"];
export type ExportFormatInfo = Schemas["ExportFormatInfo"];
export type HowItWorks = Schemas["HowItWorks"];
export type PlanStage = Schemas["PlanStage"];
export type TuneHint = Schemas["TuneHint"];
export type TaskKind = Schemas["TaskKind"];
export type Task = Schemas["Task"];
export type TaskList = Schemas["TaskList"];
export type Lang = Schemas["Lang"];
export type LessonSummary = Schemas["LessonSummary"];
export type LessonList = Schemas["LessonList"];
export type LessonDetail = Schemas["LessonDetail"];
export type UploadOutcome = Schemas["UploadOutcome"];
export type UploadResult = Schemas["UploadResult"];
export type JobState = Schemas["JobState"];
export type ShowFilter = Schemas["ShowFilter"];
export type JobCreate = Schemas["JobCreate"];
export type JobCreated = Schemas["JobCreated"];
export type JobRow = Schemas["JobRow"];
export type JobList = Schemas["JobList"];
export type JobStatus = Schemas["JobStatus"];
export type Reroll = Schemas["Reroll"];
export type Item = Schemas["Item"];
export type Scenario = Schemas["Scenario"];
export type SetView = Schemas["SetView"];
export type Share = Schemas["Share"];
export type Practice = Schemas["Practice"];

/** Tones a chip or badge can take. */
export type Tone = ToneLabel["tone"];
