---
doc_id: POL-002
title: Purchase Approval Thresholds and Roles
department: all
version: 3.0
effective_date: 2026-07-01
---
# Purchase Approval Thresholds and Roles

## Human approval is mandatory
No purchase order is ever placed automatically. The assistant may only create a purchase request with status PENDING. A human must approve it.

## Who can approve
- Department managers approve purchase requests for their own department up to Rs 25,000 per request.
- Requests above Rs 25,000 need approval from an admin (Operations Head).
- Viewers cannot create or approve requests.

## Rejections
A rejection must always include a written reason, so the system can learn from it and auditors can review it.

## Audit
Every request, approval and rejection is written to the audit log with the user, time, inputs, forecast model version and priority-weights version.

## Machine-readable rules
approval.admin_threshold_inr: 25000
