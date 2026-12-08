---
doc_id: POL-010
title: Stock Counts and Data Quality
department: all
version: 1.5
effective_date: 2026-03-01
---
# Stock Counts and Data Quality

## Counting frequency
Food Court and Housekeeping count stock daily at closing. Facility Maintenance counts weekly and records usage in the work-order log.

## Validation before forecasting
Uploaded usage and inventory files are validated before they are used: required columns, valid dates, no negative quantities, known item codes and no duplicate rows. Files with errors are rejected as a whole.

## Discrepancies
If a physical count differs from the system stock by more than 5%, the department manager investigates and records the reason.
