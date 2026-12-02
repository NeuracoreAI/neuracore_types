# Pending Release Notes

<!--
This file contains a human-written summary for the next release.
Append your changes below. This content will be included at the top of the release changelog.

Example: "This release adds support for multi-GPU training and improves streaming performance by 40%."
-->

## Summary

<!-- Append your summary here -->

`DONE` is now in `TARGET_OUTPUT_DATA_TYPES`, so a training sample's done target starts at the input timestep instead of the next one. Policies that predict the current step's done flag were trained on the following step's flag and learned to signal done one step early.
