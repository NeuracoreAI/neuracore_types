# Pending Release Notes

<!--
This file contains a human-written summary for the next release.
Append your changes below. This content will be included at the top of the release changelog.

Example: "This release adds support for multi-GPU training and improves streaming performance by 40%."
-->

## Summary

<!-- Append your summary here -->

A code policy create request accepts provider `grok`. The API key may be empty for Grok, and `effort` may be set for Grok as well as Anthropic.


A code policy create request no longer takes `correction_rounds`. The stored job still loads that unused field. Output and complete requests can name the candidate that wrote the files, and a rollout image can name the candidate epoch that saw it.

Code policy jobs now carry `correction_rounds`, defaulting to 1. `candidate_count` is the number of programs written in each round, and its request default is 3.
