"""Build the strictly held-out 300-item MCPTrim-OOD benchmark across 12 unseen APIs.

Held-out APIs (ZERO presence in training):
  linear, sentry, notion, shopify, datadog, discord,
  supabase, cloudflare, vercel, twilio, sendgrid, confluence
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

from jqtrim.jq_runner import extract_leaf_values, run_jq
from jqtrim.schema_extractor import extract_schema_context

OUT_PATH = Path(__file__).resolve().parent.parent / "artifacts" / "datasets" / "mcptrim_ood.jsonl"
OOD_DOMAINS = [
    "linear",
    "sentry",
    "notion",
    "shopify",
    "datadog",
    "discord",
    "supabase",
    "cloudflare",
    "vercel",
    "twilio",
    "sendgrid",
    "confluence",
]


def _est_tokens(obj_or_str: Any) -> int:
    s = obj_or_str if isinstance(obj_or_str, str) else json.dumps(obj_or_str, ensure_ascii=False, separators=(",", ":"))
    return max(1, len(s) // 4)


def _pad(rng: random.Random, word: str, n: int = 18) -> str:
    return " ".join(f"{word}-{i}-{rng.randint(10,99)}" for i in range(n))


def _make_linear(rng: random.Random, v: int) -> dict[str, Any]:
    nodes = []
    for i in range(28):
        st = rng.choice(["In Progress", "Todo", "Backlog", "Done", "Cancelled"])
        pr = rng.choice([0, 1, 2, 3, 4])
        nodes.append({
            "id": f"lin-{v}-{i:03d}",
            "identifier": f"PLT-{v*100 + i}",
            "title": f"Refactor {rng.choice(['billing','webhook','indexer','sdk','auth'])} retry path #{i}",
            "description": _pad(rng, "specification detail paragraph", 14),
            "priority": pr,
            "priorityLabel": ["None", "Urgent", "High", "Medium", "Low"][pr],
            "estimate": rng.choice([1, 2, 3, 5, 8, None]),
            "url": f"https://linear.app/acme/issue/PLT-{v*100 + i}",
            "createdAt": f"2026-11-{rng.randint(1,28):02d}T08:00:00Z",
            "updatedAt": f"2026-12-{rng.randint(1,28):02d}T14:22:00Z",
            "state": {"id": f"st-{st[:3].lower()}", "name": st, "type": "completed" if st == "Done" else "started", "color": "#5e6ad2"},
            "assignee": {"id": f"usr-{i%5}", "name": rng.choice(["Nora", "Kai", "Sam", "Tara", "Dev"]), "email": f"u{i%5}@acme.io", "avatarUrl": "https://static.linear.app/avatar.png"} if rng.random() > 0.2 else None,
            "team": {"id": "tm-plt", "key": "PLT", "name": "Platform"},
            "labels": {"nodes": [{"id": f"lb-{j}", "name": nm, "color": "#ff0"} for j, nm in enumerate(rng.sample(["bug", "infra", "urgent", "dx", "q4"], k=rng.randint(0, 3)))]},
            "cycle": {"number": 40 + (i % 3), "name": f"Cycle {40 + (i % 3)}"} if rng.random() > 0.25 else None,
            "comments": {"nodes": [{"body": _pad(rng, "comment", 10)}]},
        })
    return {"data": {"issues": {"pageInfo": {"hasNextPage": True, "endCursor": "cur-99"}, "nodes": nodes}}}


def _make_sentry(rng: random.Random, v: int) -> list[dict[str, Any]]:
    out = []
    for i in range(26):
        lvl = rng.choice(["fatal", "error", "error", "warning", "info"])
        st = rng.choice(["unresolved", "unresolved", "resolved", "ignored"])
        out.append({
            "id": str(8800000 + v * 100 + i),
            "shortId": f"API-{v*50 + i}",
            "title": f"{rng.choice(['KeyError', 'TimeoutError', 'NullPointerException', 'RateLimitError'])}: failed on {rng.choice(['/v1/sync', '/v2/export', '/webhooks', '/auth'])}",
            "culprit": f"services/{rng.choice(['core', 'edge', 'jobs'])}.py in handle_{i}",
            "permalink": f"https://sentry.io/organizations/acme/issues/{8800000+i}/",
            "level": lvl,
            "status": st,
            "count": str(rng.randint(3, 14500)),
            "userCount": rng.randint(1, 2400),
            "firstSeen": f"2026-11-{rng.randint(1,28):02d}T10:00:00Z",
            "lastSeen": f"2026-12-{rng.randint(1,28):02d}T21:15:00Z",
            "platform": rng.choice(["python", "node", "go", "rust"]),
            "project": {"id": f"proj-{i%3}", "name": rng.choice(["api-prod", "web-app", "worker"]), "slug": "api-prod"},
            "assignedTo": {"type": "user", "name": rng.choice(["Elena", "Marco", "Priya"])} if rng.random() > 0.3 else None,
            "metadata": {"type": "Error", "value": _pad(rng, "stacktrace_frame", 20), "filename": f"app/mod_{i%6}.py"},
            "stats": {"24h": [[1766900000 + h * 3600, rng.randint(0, 40)] for h in range(12)]},
        })
    return out


def _make_notion(rng: random.Random, v: int) -> dict[str, Any]:
    results = []
    for i in range(26):
        cat = rng.choice(["Architecture", "RFC", "Runbook", "Postmortem", "Roadmap"])
        st = rng.choice(["Published", "Draft", "Review", "Archived"])
        results.append({
            "object": "page",
            "id": f"ntn-{v}-{i:04d}-abcd",
            "created_time": f"2026-10-{rng.randint(1,28):02d}T11:00:00.000Z",
            "last_edited_time": f"2026-12-{rng.randint(1,28):02d}T18:30:00.000Z",
            "archived": st == "Archived",
            "url": f"https://www.notion.so/acme/doc-{v}-{i}",
            "parent": {"type": "database_id", "database_id": "db-eng-docs"},
            "cover": {"type": "external", "external": {"url": "https://images.unsplash.com/" + "x" * 90}},
            "icon": {"type": "emoji", "emoji": "📄"},
            "properties": {
                "Name": {"id": "title", "type": "title", "title": [{"type": "text", "plain_text": f"{cat}: Proposal #{v*10+i}", "annotations": {"bold": False, "italic": False}}]},
                "Status": {"id": "st", "type": "select", "select": {"name": st, "color": "blue"}},
                "Category": {"id": "cat", "type": "select", "select": {"name": cat, "color": "green"}},
                "Owner": {"id": "own", "type": "people", "people": [{"id": f"p-{i%4}", "name": rng.choice(["Liam", "Zoe", "Ari", "Mei"])}] if rng.random() > 0.15 else []},
                "Score": {"id": "sc", "type": "number", "number": rng.choice([1, 3, 5, 8, None])},
                "Summary": {"id": "sum", "type": "rich_text", "rich_text": [{"plain_text": _pad(rng, "rfc_excerpt", 16)}]},
            },
        })
    return {"object": "list", "results": results, "has_more": True, "next_cursor": "nxt-123", "type": "page_or_database"}


def _make_shopify(rng: random.Random, v: int) -> dict[str, Any]:
    orders = []
    for i in range(25):
        fin = rng.choice(["paid", "paid", "pending", "refunded", "partially_refunded"])
        ful = rng.choice(["fulfilled", "unfulfilled", "partial", None])
        items = [
            {
                "id": 9000 + i * 10 + j,
                "title": rng.choice(["Mechanical Keyboard", "USB-C Hub", "Studio Mic", "Monitor Arm", "Desk Mat"]),
                "sku": f"SKU-{rng.randint(100,999)}",
                "quantity": rng.randint(1, 4),
                "price": f"{rng.choice([29, 79, 149, 249])}.00",
                "grams": rng.randint(100, 2000),
                "tax_lines": [{"title": "CA Tax", "rate": 0.0825, "price": "4.50"}],
            }
            for j in range(rng.randint(1, 3))
        ]
        orders.append({
            "id": 500000 + v * 100 + i,
            "order_number": 2000 + v * 100 + i,
            "email": f"shopper{i}@mail.test",
            "total_price": f"{rng.randint(35, 920)}.50",
            "currency": rng.choice(["USD", "USD", "EUR", "CAD"]),
            "financial_status": fin,
            "fulfillment_status": ful,
            "created_at": f"2026-12-{rng.randint(1,28):02d}T12:00:00-05:00",
            "note": _pad(rng, "shipping_instruction", 15),
            "customer": {"id": 3000 + i, "first_name": rng.choice(["Mia", "Noah", "Uma", "Leo"]), "last_name": "Test", "orders_count": rng.randint(1, 15)},
            "shipping_address": {"city": rng.choice(["Austin", "Seattle", "Toronto", "Dublin"]), "country": rng.choice(["US", "CA", "IE"]), "address1": _pad(rng, "addr", 6)},
            "line_items": items,
            "client_details": {"browser_ip": "192.0.2.10", "user_agent": "Mozilla/5.0 " + "x" * 100},
        })
    return {"orders": orders}


def _make_datadog(rng: random.Random, v: int) -> dict[str, Any]:
    monitors = []
    for i in range(28):
        st = rng.choice(["OK", "OK", "Alert", "Warn", "No Data"])
        monitors.append({
            "id": 70000 + v * 100 + i,
            "name": f"[{rng.choice(['prod','staging'])}] {rng.choice(['p99 latency','error rate','cpu sat','disk full','queue lag'])} on svc-{i%6}",
            "type": rng.choice(["metric alert", "query alert", "log alert", "apm"]),
            "overall_state": st,
            "priority": rng.choice([1, 2, 3, None]),
            "query": f"avg(last_5m):avg:trace.http.request.duration{{env:prod,service:svc-{i%6}}} > {rng.randint(100,2000)}",
            "message": _pad(rng, "runbook_alert_text", 18),
            "tags": rng.sample(["team:core", "team:data", "env:prod", "tier:1", "pagerduty"], k=rng.randint(1, 3)),
            "creator": {"name": rng.choice(["Ops Bot", "Vikram", "Chloe"]), "email": "ops@acme.io"},
            "created": f"2026-09-{rng.randint(1,28):02d}T00:00:00Z",
            "modified": f"2026-12-{rng.randint(1,28):02d}T06:00:00Z",
            "options": {"notify_no_data": True, "thresholds": {"critical": rng.randint(50, 500), "warning": rng.randint(10, 49)}, "silenced": {}},
        })
    return {"monitors": monitors}


def _make_discord(rng: random.Random, v: int) -> list[dict[str, Any]]:
    msgs = []
    for i in range(30):
        msgs.append({
            "id": str(130000000000 + v * 1000 + i),
            "channel_id": "9988776655",
            "content": f"Release note #{i}: " + _pad(rng, "discussion_body", 14),
            "timestamp": f"2026-12-{rng.randint(1,28):02d}T{rng.randint(0,23):02d}:12:00+00:00",
            "pinned": i % 7 == 0,
            "type": 0,
            "author": {"id": f"au-{i%5}", "username": rng.choice(["dev_ana", "rust_ben", "ml_sid", "infra_jo", "pm_kim"]), "bot": i % 9 == 0, "avatar": "a_" + "f" * 32},
            "mentions": [{"id": f"au-{(i+1)%5}", "username": "pinged"}] if rng.random() < 0.4 else [],
            "attachments": [{"id": f"att-{i}", "filename": "trace.log", "size": rng.randint(1024, 99999), "url": "https://cdn.discordapp.com/" + "x" * 60}] if rng.random() < 0.35 else [],
            "reactions": [{"emoji": {"name": rng.choice(["🔥", "👀", "✅"])}, "count": rng.randint(1, 18)}] if rng.random() < 0.55 else None,
        })
    return msgs


def _make_supabase(rng: random.Random, v: int) -> list[dict[str, Any]]:
    rows = []
    for i in range(32):
        rows.append({
            "id": f"sb-{v}-{i:04d}",
            "workspace_id": f"ws-{i%4}",
            "plan": rng.choice(["free", "pro", "team", "enterprise"]),
            "active": rng.random() > 0.2,
            "monthly_usage_usd": round(rng.uniform(0, 1800), 2),
            "api_calls": rng.randint(1000, 950000),
            "region": rng.choice(["us-east-1", "eu-west-1", "ap-south-1"]),
            "owner_email": f"owner{i}@startup.dev",
            "created_at": f"2026-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}T00:00:00Z",
            "settings": {"rls_enabled": rng.choice([True, False]), "pitr_days": rng.choice([0, 7, 14]), "notes": _pad(rng, "pg_config", 14)},
            "last_error": {"code": "42P01", "message": "relation missing"} if rng.random() < 0.2 else None,
        })
    return rows


def _make_cloudflare(rng: random.Random, v: int) -> dict[str, Any]:
    recs = []
    for i in range(30):
        rtype = rng.choice(["A", "AAAA", "CNAME", "TXT", "MX"])
        recs.append({
            "id": f"cf-{v}-{i:03d}abcd",
            "zone_id": "zone-main-01",
            "zone_name": "acme.dev",
            "name": f"{rng.choice(['api','app','docs','cdn','mail','edge'])}{i}.acme.dev",
            "type": rtype,
            "content": f"203.0.113.{i+1}" if rtype == "A" else f"target-{i}.provider.net",
            "proxiable": rtype in {"A", "AAAA", "CNAME"},
            "proxied": rtype in {"A", "AAAA"} and rng.random() > 0.3,
            "ttl": rng.choice([1, 60, 300, 3600]),
            "locked": False,
            "comment": _pad(rng, "dns_audit_comment", 12) if rng.random() > 0.4 else None,
            "created_on": f"2026-08-{rng.randint(1,28):02d}T00:00:00Z",
            "modified_on": f"2026-12-{rng.randint(1,28):02d}T00:00:00Z",
            "meta": {"auto_added": False, "managed_by_apps": False, "managed_by_argo_tunnel": False},
        })
    return {"success": True, "errors": [], "messages": [], "result": recs, "result_info": {"page": 1, "per_page": 30, "total_count": 30}}


def _make_vercel(rng: random.Random, v: int) -> dict[str, Any]:
    deps = []
    for i in range(28):
        st = rng.choice(["READY", "READY", "ERROR", "BUILDING", "CANCELED"])
        deps.append({
            "uid": f"dpl_{v}_{i:04d}xyz",
            "name": rng.choice(["web-prod", "marketing", "docs-site", "admin-ui"]),
            "url": f"app-{v}-{i}.vercel.app",
            "state": st,
            "target": rng.choice(["production", "preview", None]),
            "created": 1766000000000 + i * 7200000,
            "ready": 1766000045000 + i * 7200000 if st == "READY" else None,
            "creator": {"uid": f"u{i%4}", "username": rng.choice(["ryan", "sara", "todd", "ivy"]), "email": f"u{i%4}@acme.dev"},
            "meta": {"githubCommitRef": rng.choice(["main", "feat/ui", "fix/ssr"]), "githubCommitMessage": _pad(rng, "commit_msg", 12), "githubCommitSha": f"{rng.randint(10**9,9*10**9):x}"},
            "inspectorUrl": f"https://vercel.com/acme/web-prod/{i}",
            "regions": ["iad1", "sfo1"],
        })
    return {"deployments": deps, "pagination": {"count": len(deps), "next": None}}


def _make_twilio(rng: random.Random, v: int) -> dict[str, Any]:
    msgs = []
    for i in range(28):
        st = rng.choice(["delivered", "delivered", "failed", "undelivered", "queued"])
        msgs.append({
            "sid": f"SM{v}{i:04d}99887766",
            "from": "+14155550100",
            "to": f"+1415555{rng.randint(1000,9999)}",
            "body": f"Alert code {1000+i}: " + _pad(rng, "sms_text", 10),
            "status": st,
            "direction": rng.choice(["outbound-api", "inbound"]),
            "error_code": rng.choice([30003, 30007, 21211]) if st in {"failed", "undelivered"} else None,
            "error_message": "Carrier rejected message" if st in {"failed", "undelivered"} else None,
            "price": f"-0.0079",
            "price_unit": "USD",
            "num_segments": str(rng.randint(1, 3)),
            "date_sent": f"Tue, {rng.randint(1,28):02d} Dec 2026 12:00:00 +0000",
            "subresource_uris": {"media": f"/media/{i}/" + "x" * 60},
        })
    return {"messages": msgs, "page": 0, "page_size": 28, "next_page_uri": None}


def _make_sendgrid(rng: random.Random, v: int) -> dict[str, Any]:
    events = []
    for i in range(30):
        ev = rng.choice(["delivered", "delivered", "bounce", "dropped", "open", "click"])
        events.append({
            "sg_message_id": f"sg-{v}-{i:04d}.filter",
            "email": f"recipient{i}@domain{i%5}.com",
            "event": ev,
            "timestamp": 1766500000 + i * 1800,
            "reason": "550 User unknown" if ev in {"bounce", "dropped"} else None,
            "category": rng.sample(["transactional", "digest", "billing", "onboarding"], k=rng.randint(1, 2)),
            "smtp-id": f"<msg{i}@mail.acme.dev>",
            "useragent": "Mozilla/5.0 " + _pad(rng, "ua_token", 12),
            "ip": f"198.51.100.{i+1}",
            "attempt": "1",
        })
    return {"messages": events, "query": "status=all"}


def _make_confluence(rng: random.Random, v: int) -> dict[str, Any]:
    pages = []
    for i in range(25):
        sp = rng.choice(["ENG", "OPS", "SEC", "PROD"])
        pages.append({
            "id": str(440000 + v * 100 + i),
            "type": "page",
            "status": rng.choice(["current", "current", "draft", "archived"]),
            "title": f"{sp} Guide: {rng.choice(['Onboarding', 'Incident SLA', 'DB Failover', 'API Auth', 'Release Flow'])} v{i%5+1}",
            "space": {"id": 100 + i % 4, "key": sp, "name": f"{sp} Space"},
            "version": {"number": rng.randint(1, 18), "when": f"2026-12-{rng.randint(1,28):02d}T10:00:00Z", "by": {"displayName": rng.choice(["Omar", "Lina", "Ken", "Fay"])}},
            "body": {"storage": {"value": "<p>" + _pad(rng, "confluence_html_body", 22) + "</p>", "representation": "storage"}},
            "metadata": {"labels": {"results": [{"name": lb} for lb in rng.sample(["wiki", "ops", "critical", "faq"], k=rng.randint(0, 3))]}},
            "_links": {"webui": f"/spaces/{sp}/pages/{440000+i}", "tinyui": f"/x/{v}{i}"},
        })
    return {"results": pages, "start": 0, "limit": 25, "size": len(pages)}


# Each domain returns (generator_fn, list of (intent, mode, jq_program, required_key_hint))
DOMAIN_TASKS: dict[str, tuple[Any, list[tuple[str, str, str]]]] = {
    "linear": (_make_linear, [
        ("List all Urgent or High priority issues with identifier, title, status, and assignee name", "trim_strict",
         '[(.data.issues.nodes // [])[] | select(.priority == 1 or .priority == 2) | {identifier, title, state: .state.name, assignee: .assignee.name}]'),
        ("Keep In Progress issues with their url, estimate, and labels", "trim_safe",
         '[(.data.issues.nodes // [])[] | select(.state.name == "In Progress") | {id, identifier, title, url, status: .state.name, estimate, labels: [(.labels.nodes // [])[].name]}]'),
        ("Return unassigned open issues (not Done or Cancelled)", "trim_strict",
         '[(.data.issues.nodes // [])[] | select(.assignee == null and .state.name != "Done" and .state.name != "Cancelled") | {identifier, title, priority: .priorityLabel}]'),
        ("Extract issues belonging to Cycle 41 with identifier, title, and estimate", "trim_safe",
         '[(.data.issues.nodes // [])[] | select((.cycle?.number // null) == 41) | {id, identifier, title, url, status: .state.name, estimate}]'),
        ("Count issues grouped by state name", "exact",
         '(.data.issues.nodes // []) | group_by(.state.name) | map({state: .[0].state.name, count: length})'),
    ]),
    "sentry": (_make_sentry, [
        ("Return unresolved fatal or error issues with shortId, title, count, and userCount", "trim_strict",
         '[.[] | select(.status == "unresolved" and (.level == "fatal" or .level == "error")) | {shortId, title, count, userCount}]'),
        ("List unassigned unresolved issues with permalink, platform, and culprit", "trim_safe",
         '[.[] | select(.status == "unresolved" and .assignedTo == null) | {id, shortId, title, status, permalink, platform, culprit}]'),
        ("Find top 5 issues by affected userCount with shortId, title, and userCount", "trim_strict",
         'sort_by(-.userCount)[:5] | map({shortId, title, userCount})'),
        ("Return python issues with id, shortId, title, status, lastSeen", "trim_safe",
         '[.[] | select(.platform == "python") | {id, shortId, title, status, url: .permalink, lastSeen}]'),
        ("Count issues grouped by platform", "exact",
         'group_by(.platform) | map({platform: .[0].platform, count: length})'),
    ]),
    "notion": (_make_notion, [
        ("Extract Published pages with title, category, and last_edited_time", "trim_strict",
         '[(.results // [])[] | select(.properties.Status.select.name == "Published") | {title: (.properties.Name.title[0].plain_text // null), category: .properties.Category.select.name, last_edited_time}]'),
        ("List non-archived pages with id, url, title, status, and owner names", "trim_safe",
         '[(.results // [])[] | select(.archived == false) | {id, url, title: (.properties.Name.title[0].plain_text // null), status: .properties.Status.select.name, owners: [(.properties.Owner.people // [])[].name]}]'),
        ("Return Draft or Review pages whose Score is not null", "trim_strict",
         '[(.results // [])[] | select((.properties.Status.select.name == "Draft" or .properties.Status.select.name == "Review") and .properties.Score.number != null) | {title: (.properties.Name.title[0].plain_text // null), status: .properties.Status.select.name, score: .properties.Score.number}]'),
        ("Get Postmortem pages with id, title, url, and status", "trim_safe",
         '[(.results // [])[] | select(.properties.Category.select.name == "Postmortem") | {id, url, title: (.properties.Name.title[0].plain_text // null), status: .properties.Status.select.name}]'),
        ("Count pages grouped by Status", "exact",
         '(.results // []) | group_by(.properties.Status.select.name) | map({status: .[0].properties.Status.select.name, count: length})'),
    ]),
    "shopify": (_make_shopify, [
        ("List unfulfilled paid orders with order_number, total_price, and currency", "trim_strict",
         '[(.orders // [])[] | select(.financial_status == "paid" and .fulfillment_status == "unfulfilled") | {order_number, total_price, currency}]'),
        ("Extract refunded or partially_refunded orders with id, customer name, city, and line item titles", "trim_safe",
         '[(.orders // [])[] | select(.financial_status == "refunded" or .financial_status == "partially_refunded") | {id, order_number, status: .financial_status, customer: .customer.first_name, city: .shipping_address.city, items: [(.line_items // [])[].title]}]'),
        ("List all line items with sku, title, and quantity across paid orders", "trim_strict",
         '[(.orders // [])[] | select(.financial_status == "paid") | (.line_items // [])[] | {sku, title, quantity}]'),
        ("Return orders shipped to US with id, order_number, financial_status, and total_price", "trim_safe",
         '[(.orders // [])[] | select(.shipping_address.country == "US") | {id, order_number, status: .financial_status, total_price, currency}]'),
        ("Count orders grouped by financial_status", "exact",
         '(.orders // []) | group_by(.financial_status) | map({status: .[0].financial_status, count: length})'),
    ]),
    "datadog": (_make_datadog, [
        ("Return Alert or Warn monitors with id, name, and overall_state", "trim_strict",
         '[(.monitors // [])[] | select(.overall_state == "Alert" or .overall_state == "Warn") | {id, name, state: .overall_state}]'),
        ("List priority 1 or 2 monitors with id, name, status, tags, and critical threshold", "trim_safe",
         '[(.monitors // [])[] | select(.priority == 1 or .priority == 2) | {id, name, status: .overall_state, priority, tags, critical: .options.thresholds.critical}]'),
        ("Find monitors tagged tier:1 with name, state, and query", "trim_strict",
         '[(.monitors // [])[] | select((.tags // []) | index("tier:1") != null) | {name, state: .overall_state, query}]'),
        ("Return No Data monitors with id, name, status, and creator name", "trim_safe",
         '[(.monitors // [])[] | select(.overall_state == "No Data") | {id, name, status: .overall_state, creator: .creator.name}]'),
        ("Count monitors grouped by overall_state", "exact",
         '(.monitors // []) | group_by(.overall_state) | map({state: .[0].overall_state, count: length})'),
    ]),
    "discord": (_make_discord, [
        ("List pinned messages with id, author username, and timestamp", "trim_strict",
         '[.[] | select(.pinned == true) | {id, author: .author.username, timestamp}]'),
        ("Extract messages with attachments keeping id, author username, filename, and size", "trim_safe",
         '[.[] | select((.attachments // []) | length > 0) | {id, author: .author.username, attachments: [(.attachments // [])[] | {filename, size}]}]'),
        ("Return non-bot messages that have reactions with author username and reaction count sum", "trim_strict",
         '[.[] | select(.author.bot == false and ((.reactions // []) | length > 0)) | {author: .author.username, total_reactions: ([(.reactions // [])[].count] | add // 0)}]'),
        ("List bot messages with id, author username, and timestamp", "trim_safe",
         '[.[] | select(.author.bot == true) | {id, author: .author.username, timestamp}]'),
        ("Count messages per author username", "exact",
         'group_by(.author.username) | map({username: .[0].author.username, count: length})'),
    ]),
    "supabase": (_make_supabase, [
        ("List active workspaces on pro or enterprise plan with id, region, and monthly_usage_usd", "trim_strict",
         '[.[] | select(.active == true and (.plan == "pro" or .plan == "enterprise")) | {id, plan, region, monthly_usage_usd}]'),
        ("Extract rows with non-null last_error keeping id, workspace_id, plan, and error code/message", "trim_safe",
         '[.[] | select(.last_error != null) | {id, workspace_id, plan, error: .last_error}]'),
        ("Return rows where RLS is disabled with id, owner_email, and region", "trim_strict",
         '[.[] | select(.settings.rls_enabled == false) | {id, owner_email, region}]'),
        ("List top 5 workspaces by api_calls with id, plan, and api_calls", "trim_strict",
         'sort_by(-.api_calls)[:5] | map({id, plan, api_calls})'),
        ("Sum monthly_usage_usd grouped by plan", "exact",
         'group_by(.plan) | map({plan: .[0].plan, total_usd: (map(.monthly_usage_usd) | add)})'),
    ]),
    "cloudflare": (_make_cloudflare, [
        ("List proxied A or AAAA records with name, type, and content", "trim_strict",
         '[(.result // [])[] | select(.proxied == true and (.type == "A" or .type == "AAAA")) | {name, type, content}]'),
        ("Extract records with non-null comments keeping id, name, type, content, and comment", "trim_safe",
         '[(.result // [])[] | select(.comment != null) | {id, name, type, content, comment}]'),
        ("Return CNAME records with name, content, and ttl", "trim_strict",
         '[(.result // [])[] | select(.type == "CNAME") | {name, content, ttl}]'),
        ("Find records with ttl equal to 1 (auto) keeping id, name, type, and proxied", "trim_safe",
         '[(.result // [])[] | select(.ttl == 1) | {id, name, type, proxied}]'),
        ("Count DNS records grouped by type", "exact",
         '(.result // []) | group_by(.type) | map({type: .[0].type, count: length})'),
    ]),
    "vercel": (_make_vercel, [
        ("Return production ERROR deployments with uid, url, and creator username", "trim_strict",
         '[(.deployments // [])[] | select(.target == "production" and .state == "ERROR") | {uid, url, creator: .creator.username}]'),
        ("List READY deployments with uid, name, url, state, and branch", "trim_safe",
         '[(.deployments // [])[] | select(.state == "READY") | {id: .uid, name, url, status: .state, branch: .meta.githubCommitRef}]'),
        ("Extract deployments on main branch with name, state, and commit sha", "trim_strict",
         '[(.deployments // [])[] | select(.meta.githubCommitRef == "main") | {name, state, sha: .meta.githubCommitSha}]'),
        ("Return BUILDING or CANCELED deployments with id, name, url, status, and inspectorUrl", "trim_safe",
         '[(.deployments // [])[] | select(.state == "BUILDING" or .state == "CANCELED") | {id: .uid, name, url, status: .state, inspectorUrl}]'),
        ("Count deployments grouped by state", "exact",
         '(.deployments // []) | group_by(.state) | map({state: .[0].state, count: length})'),
    ]),
    "twilio": (_make_twilio, [
        ("List failed or undelivered messages with sid, to, status, and error_code", "trim_strict",
         '[(.messages // [])[] | select(.status == "failed" or .status == "undelivered") | {sid, to, status, error_code}]'),
        ("Extract outbound-api messages keeping sid, status, error_code, error_message, and num_segments", "trim_safe",
         '[(.messages // [])[] | select(.direction == "outbound-api") | {id: .sid, status, error_code, error_message, num_segments}]'),
        ("Return delivered messages with to, date_sent, and price", "trim_strict",
         '[(.messages // [])[] | select(.status == "delivered") | {to, date_sent, price}]'),
        ("List inbound messages with sid, from, status, and date_sent", "trim_safe",
         '[(.messages // [])[] | select(.direction == "inbound") | {id: .sid, from, status, date_sent}]'),
        ("Count messages grouped by status", "exact",
         '(.messages // []) | group_by(.status) | map({status: .[0].status, count: length})'),
    ]),
    "sendgrid": (_make_sendgrid, [
        ("List bounce or dropped events with email, event, and reason", "trim_strict",
         '[(.messages // [])[] | select(.event == "bounce" or .event == "dropped") | {email, event, reason}]'),
        ("Extract billing category events with sg_message_id, email, event, and smtp-id", "trim_safe",
         '[(.messages // [])[] | select((.category // []) | index("billing") != null) | {id: .sg_message_id, email, status: .event, "smtp-id": ."smtp-id"}]'),
        ("Return delivered events with email and timestamp", "trim_strict",
         '[(.messages // [])[] | select(.event == "delivered") | {email, timestamp}]'),
        ("List open or click events with sg_message_id, email, event, and ip", "trim_safe",
         '[(.messages // [])[] | select(.event == "open" or .event == "click") | {id: .sg_message_id, email, status: .event, ip}]'),
        ("Count email events grouped by event type", "exact",
         '(.messages // []) | group_by(.event) | map({event: .[0].event, count: length})'),
    ]),
    "confluence": (_make_confluence, [
        ("List current pages in space ENG with title, version number, and author", "trim_strict",
         '[(.results // [])[] | select(.status == "current" and .space.key == "ENG") | {title, version: .version.number, author: .version.by.displayName}]'),
        ("Extract pages labeled critical keeping id, title, status, space key, and webui link", "trim_safe",
         '[(.results // [])[] | select(([(.metadata.labels.results // [])[].name] | index("critical")) != null) | {id, title, status, space: .space.key, url: ._links.webui}]'),
        ("Return draft or archived pages with title, status, and space name", "trim_strict",
         '[(.results // [])[] | select(.status == "draft" or .status == "archived") | {title, status, space: .space.name}]'),
        ("Get OPS pages with id, title, status, version number, and webui", "trim_safe",
         '[(.results // [])[] | select(.space.key == "OPS") | {id, title, status, version: .version.number, url: ._links.webui}]'),
        ("Count pages grouped by space key", "exact",
         '(.results // []) | group_by(.space.key) | map({space: .[0].space.key, count: length})'),
    ]),
}


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(2026999)
    items: list[dict[str, Any]] = []
    # 12 domains × 5 tasks × 5 payload variants = 300 strictly held-out OOD items
    for dom in OOD_DOMAINS:
        gen_fn, tasks = DOMAIN_TASKS[dom]
        for v in range(5):
            payload = gen_fn(rng, v)
            raw_bytes = len(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
            raw_tokens = _est_tokens(payload)
            schema_ctx = extract_schema_context(payload)
            for t_idx, (intent, mode, prog) in enumerate(tasks):
                res = run_jq(prog, payload)
                if not res.ok:
                    raise RuntimeError(f"OOD reference jq failed for {dom} v={v} t={t_idx}: {res.stderr}\nprog={prog}")
                expected = res.outputs
                out_tokens = _est_tokens(res.raw_stdout) if res.raw_stdout else 0
                leaves = sorted(extract_leaf_values(expected))
                rec = {
                    "id": f"mcptrim-{dom}-v{v}-t{t_idx}",
                    "domain": dom,
                    "mode": mode,
                    "intent": intent,
                    "input_bytes": raw_bytes,
                    "raw_tokens": raw_tokens,
                    "ref_output_tokens": out_tokens,
                    "ref_compression_pct": round((1.0 - out_tokens / max(1, raw_tokens)) * 100.0, 2),
                    "reference_program": prog,
                    "expected_output": expected,
                    "required_entities": leaves[:200],
                    "schema_context": schema_ctx,
                    "input": payload,
                    "order_insensitive": (mode != "exact" and "sort_by" not in prog),
                    "sha256": hashlib.sha256(f"{dom}:{v}:{t_idx}:{prog}".encode()).hexdigest()[:12],
                }
                items.append(rec)

    with OUT_PATH.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    avg_bytes = sum(x["input_bytes"] for x in items) / len(items)
    avg_comp = sum(x["ref_compression_pct"] for x in items if x["mode"] != "exact") / sum(1 for x in items if x["mode"] != "exact")
    print(json.dumps({
        "total_items": len(items),
        "domains": len(OOD_DOMAINS),
        "avg_payload_bytes": round(avg_bytes, 1),
        "avg_ref_trim_compression_pct": round(avg_comp, 2),
        "path": str(OUT_PATH),
    }, indent=2))


if __name__ == "__main__":
    main()
