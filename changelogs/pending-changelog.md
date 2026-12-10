# Pending Release Notes

<!--
This file contains a human-written summary for the next release.
Append your changes below. This content will be included at the top of the release changelog.

Example: "This release adds support for multi-GPU training and improves streaming performance by 40%."
-->

## Summary

<!-- Append your summary here -->

`SynchronizationDetails` has a new `synthesize_done_tail_s` setting (default `None`). When set, a recording that never logged `DONE` gets a done flag made up before synchronization: done for its last `synthesize_done_tail_s` seconds and not done before. Recordings that logged `DONE` are unchanged. The value is part of the hash, so datasets synchronized with different values are kept apart.
