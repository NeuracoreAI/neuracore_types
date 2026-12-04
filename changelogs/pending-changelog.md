# Pending Release Notes

<!--
This file contains a human-written summary for the next release.
Append your changes below. This content will be included at the top of the release changelog.

Example: "This release adds support for multi-GPU training and improves streaming performance by 40%."
-->

## Summary

<!-- Append your summary here -->

`DONE` is now in `TARGET_OUTPUT_DATA_TYPES`, so a training sample's done target starts at the input timestep instead of the next one. Policies that predict the current step's done flag were trained on the following step's flag and learned to signal done one step early.

Import sessions: `ImportSession`, `ImportSessionCreateRequest`,
`ImportSessionItemState` and `ImportSessionItemKeysPage`. A session records how
many recordings an import selected (`expected_recording_count`) and reports
`recording_count` and `is_complete` from the item keys saved so far.
`ImportSessionCreateRequest` requires a `fingerprint` of the import source and
its selected items and takes an optional `label`; the same robot, dataset,
fingerprint and label name the same session, so rerunning an import resumes it.

Recording provenance: `RecordingSource` is a discriminated union of
`RobotInstanceSource` (`instance`) and `ImportSessionSource`
(`import_session_id`, `item_key`), tagged by `type` (`RecordingSourceType`).
`ImportRecordingStartRequest` (`item_key`, `start_time`,
`start_timestamp_us`) starts the recording of one item of an import session;
the session sets its robot and dataset. `RecordingStartRequest` is unchanged
and still records a robot instance. `Recording` and `PendingRecording` have an optional `source`; a
recording stored with only an `instance` reads it as a robot instance source.
`Recording.instance` is now a read-only `int | None` derived from `source`. It
is None for imported recordings, which leave it out of their JSON so older
clients read their default instead of failing validation.

Recording notifications: `BaseRecodingUpdatePayload.instance` is now optional
and None for imported recordings, so SAVED, DISCARDED and EXPIRED can report
them. START and STOP payloads still require an instance, since only live robot
recordings start and stop.
