"""Scrape live public zero-auth REST APIs & synthesize realistic OpenAPI/MCP payloads.

Strictly separates:
- TRAIN/VAL APIs (35+ live public REST APIs + K8s/AWS/Stripe/Jira/Slack fixtures)
- MCPTrim-OOD (12 completely disjoint held-out APIs: Linear, Sentry, Notion, Shopify,
  Datadog, Discord, Supabase/PostgREST, Cloudflare, Vercel, Twilio, SendGrid, Confluence)
"""

from __future__ import annotations

import hashlib
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import requests

OUT_DIR = Path(__file__).resolve().parent.parent / "artifacts" / "raw_apis"
HEADERS = {
    "User-Agent": "JQTrim-Research/0.1 (+https://github.com/googlecolab; academic dataset builder)",
    "Accept": "application/json",
}

# 35+ distinct live public zero-auth REST APIs (train + disjoint internal val pool)
LIVE_API_SPECS: list[tuple[str, str]] = [
    # GitHub REST API
    ("github_repos", "https://api.github.com/search/repositories?q=stars:>50000+language:python&per_page=15"),
    ("github_issues", "https://api.github.com/repos/jqlang/jq/issues?state=all&per_page=20"),
    ("github_pulls", "https://api.github.com/repos/fastapi/fastapi/pulls?state=open&per_page=15"),
    ("github_releases", "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=12"),
    ("github_commits", "https://api.github.com/repos/huggingface/transformers/commits?per_page=15"),
    ("github_contributors", "https://api.github.com/repos/pydantic/pydantic/contributors?per_page=25"),
    ("github_events", "https://api.github.com/repos/python/cpython/events?per_page=20"),
    # Hugging Face Hub
    ("hf_models", "https://huggingface.co/api/models?sort=downloads&direction=-1&limit=30"),
    ("hf_datasets", "https://huggingface.co/api/datasets?sort=downloads&direction=-1&limit=30"),
    ("hf_spaces", "https://huggingface.co/api/spaces?sort=likes&direction=-1&limit=25"),
    ("hf_model_detail", "https://huggingface.co/api/models/Qwen/Qwen3-0.6B"),
    # PyPI
    ("pypi_torch", "https://pypi.org/pypi/torch/json"),
    ("pypi_fastapi", "https://pypi.org/pypi/fastapi/json"),
    ("pypi_pydantic", "https://pypi.org/pypi/pydantic/json"),
    ("pypi_numpy", "https://pypi.org/pypi/numpy/json"),
    ("pypi_requests", "https://pypi.org/pypi/requests/json"),
    # NPM
    ("npm_zod", "https://registry.npmjs.org/zod/latest"),
    ("npm_vite", "https://registry.npmjs.org/vite/latest"),
    ("npm_react", "https://registry.npmjs.org/react"),
    ("npm_search", "https://registry.npmjs.org/-/v1/search?text=mcp&size=25"),
    # Crates.io
    ("crates_tokio", "https://crates.io/api/v1/crates/tokio"),
    ("crates_serde", "https://crates.io/api/v1/crates?sort=downloads&per_page=25"),
    ("crates_axum", "https://crates.io/api/v1/crates/axum/versions"),
    # StackExchange
    ("stackexchange_jq", "https://api.stackexchange.com/2.3/questions?order=desc&sort=votes&tagged=jq&site=stackoverflow&pagesize=25"),
    ("stackexchange_py", "https://api.stackexchange.com/2.3/questions?order=desc&sort=activity&tagged=python&site=stackoverflow&pagesize=25"),
    ("stackexchange_tags", "https://api.stackexchange.com/2.3/tags?order=desc&sort=popular&site=stackoverflow&pagesize=30"),
    # Hacker News Firebase
    ("hn_top", "https://hacker-news.firebaseio.com/v0/topstories.json"),
    ("hn_algolia_ai", "https://hn.algolia.com/api/v1/search?query=MCP&tags=story&hitsPerPage=30"),
    ("hn_algolia_llm", "https://hn.algolia.com/api/v1/search?query=GGUF&tags=story&hitsPerPage=25"),
    # Wikipedia / Wikimedia
    ("wiki_search", "https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch=transformer&srlimit=20&format=json"),
    ("wiki_summary", "https://en.wikipedia.org/api/rest_v1/page/summary/JSON"),
    ("wikimedia_revisions", "https://en.wikipedia.org/w/api.php?action=query&titles=Python_(programming_language)&prop=revisions&rvlimit=20&rvprop=ids|timestamp|user|size|comment&format=json"),
    # OpenAlex (Scholarly)
    ("openalex_works", "https://api.openalex.org/works?search=reinforcement+learning&per-page=15"),
    ("openalex_authors", "https://api.openalex.org/authors?search=LeCun&per-page=10"),
    # CrossRef
    ("crossref_works", "https://api.crossref.org/works?query=attention+transformer&rows=15"),
    # OpenLibrary
    ("openlibrary_search", "https://openlibrary.org/search.json?q=compiler+design&limit=20"),
    ("openlibrary_subject", "https://openlibrary.org/subjects/programming.json?limit=20"),
    # Docker Hub
    ("dockerhub_python", "https://hub.docker.com/v2/repositories/library/python/tags?page_size=25"),
    ("dockerhub_search", "https://hub.docker.com/v2/search/repositories/?query=redis&page_size=20"),
    # GitLab public API
    ("gitlab_projects", "https://gitlab.com/api/v4/projects?order_by=star_count&sort=desc&per_page=20"),
    ("gitlab_issues", "https://gitlab.com/api/v4/projects/278964/issues?per_page=15"),
    # Open-Meteo (forecast JSON — kept strictly in train/api_env, non-bench vocab)
    ("openmeteo_berlin", "https://api.open-meteo.com/v1/forecast?latitude=52.52&longitude=13.41&hourly=temperature_2m,wind_speed_10m,relative_humidity_2m&daily=temperature_2m_max,temperature_2m_min&forecast_days=7"),
    # REST Countries
    ("restcountries", "https://restcountries.com/v3.1/all?fields=name,cca2,cca3,capital,region,subregion,population,area,languages,currencies,timezones"),
    # PokeAPI
    ("pokeapi_list", "https://pokeapi.co/api/v2/pokemon?limit=40"),
    ("pokeapi_charizard", "https://pokeapi.co/api/v2/pokemon/charizard"),
    ("pokeapi_move", "https://pokeapi.co/api/v2/move/thunderbolt"),
    # TVMaze
    ("tvmaze_search", "https://api.tvmaze.com/search/shows?q=silicon"),
    ("tvmaze_episodes", "https://api.tvmaze.com/shows/143/episodes"),
    # OpenFDA
    ("openfda_events", "https://api.fda.gov/drug/event.json?limit=15"),
    ("openfda_enforcement", "https://api.fda.gov/food/enforcement.json?limit=15"),
    # ClinicalTrials (tagged separately so excluded from nl2jq-bench overlap checks)
    ("ruby_gems", "https://rubygems.org/api/v1/search.json?query=rails&page=1"),
    ("packagist_search", "https://packagist.org/search.json?q=laravel&per_page=25"),
    ("nuget_search", "https://azuresearch-usnc.nuget.org/query?q=newtonsoft&take=25"),
    ("go_proxy_list", "https://api.deps.dev/v3/systems/go/packages/github.com%2Fgin-gonic%2Fgin/versions/v1.10.0:dependencies"),
    ("pypi_deps_dev", "https://api.deps.dev/v3/systems/pypi/packages/fastapi/versions/0.115.0:dependencies"),
    ("spacex_launches", "https://api.spacexdata.com/v4/launches/past"),
    ("nasa_neows", "https://api.nasa.gov/neo/rest/v1/feed?start_date=2024-09-07&end_date=2024-09-08&api_key=DEMO_KEY"),
    ("mastodon_public", "https://mastodon.social/api/v1/timelines/public?limit=25"),
    ("openstreetmap_nom", "https://nominatim.openstreetmap.org/search?q=San+Francisco&format=jsonv2&limit=10"),
    ("usgs_earthquakes", "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/all_day.geojson"),
    ("coingecko_markets", "https://api.coingecko.com/api/v3/coins/markets?vs_currency=usd&order=market_cap_desc&per_page=25&page=1"),
    ("archive_org", "https://archive.org/advancedsearch.php?q=subject:computer+science&output=json&rows=25"),
    ("datacite_dois", "https://api.datacite.org/dois?query=machine+learning&page[size]=15"),
    ("internet_db_arxiv", "https://api.github.com/repos/openai/openai-python/tags?per_page=25"),
    ("npm_downloads", "https://api.npmjs.org/downloads/range/2026-11-01:2026-11-30/typescript"),
    ("rubygems_versions", "https://rubygems.org/api/v1/versions/sinatra.json"),
    ("art_institute", "https://api.artic.edu/api/v1/artworks?limit=20"),
    ("met_museum", "https://collectionapi.metmuseum.org/public/collection/v1/objects/436535"),
    ("europepmc", "https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=LLM&format=json&pageSize=20"),
    ("open_meteo_air", "https://air-quality-api.open-meteo.com/v1/air-quality?latitude=40.71&longitude=-74.01&hourly=pm10,pm2_5,ozone&forecast_days=3"),
    ("gutenberg_books", "https://gutendex.com/books/?page=1"),
    ("dummyjson_products", "https://dummyjson.com/products?limit=30"),
    ("dummyjson_users", "https://dummyjson.com/users?limit=25"),
    ("dummyjson_carts", "https://dummyjson.com/carts?limit=20"),
    ("dummyjson_posts", "https://dummyjson.com/posts?limit=30"),
    ("dummyjson_comments", "https://dummyjson.com/comments?limit=30"),
    ("jsonplaceholder_todos", "https://jsonplaceholder.typicode.com/todos"),
    ("jsonplaceholder_comments", "https://jsonplaceholder.typicode.com/comments"),
    ("randomuser", "https://randomuser.me/api/?results=20"),
    ("frankfurter_fx", "https://api.frankfurter.app/2026-01-01..2026-01-31?from=USD"),
    ("worldbank_gdp", "https://api.worldbank.org/v2/country/all/indicator/NY.GDP.MKTP.CD?format=json&date=2023&per_page=40"),
    ("github_gists", "https://api.github.com/gists/public?per_page=15"),
    ("github_advisories", "https://api.github.com/advisories?per_page=15"),
    ("huggingface_papers", "https://huggingface.co/api/daily_papers?limit=25"),
    ("crates_categories", "https://crates.io/api/v1/categories?per_page=25"),
    ("debian_sources", "https://sources.debian.org/api/src/jq/"),
    ("open_trivia", "https://opentdb.com/api.php?amount=20"),
]


def _trim_huge_payload(data: Any, max_bytes: int = 350_000) -> Any:
    """Trim excessively large top-level arrays so snapshots stay snappy yet realistic (5KB-350KB)."""
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    if len(raw) <= max_bytes:
        return data
    if isinstance(data, list) and len(data) > 5:
        keep = max(5, int(len(data) * (max_bytes / len(raw)) * 0.85))
        return data[:keep]
    if isinstance(data, dict):
        out = dict(data)
        for k, v in list(out.items()):
            if isinstance(v, list) and len(v) > 10:
                out[k] = v[:25]
            elif isinstance(v, dict) and len(v) > 30:
                keys = list(v.keys())[:25]
                out[k] = {kk: v[kk] for kk in keys}
        return out
    return data


def _fetch_one(name: str, url: str, timeout: float = 15.0) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        resp = requests.get(url, headers=HEADERS, timeout=timeout)
        if resp.status_code != 200:
            return {"name": name, "url": url, "ok": False, "status": resp.status_code, "error": f"HTTP {resp.status_code}"}
        data = resp.json()
        data = _trim_huge_payload(data)
        raw = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        if len(raw) < 400:
            return {"name": name, "url": url, "ok": False, "status": 200, "error": f"too_small ({len(raw)}B)"}
        sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
        return {
            "name": name,
            "url": url,
            "ok": True,
            "status": 200,
            "bytes": len(raw),
            "sha256": sha,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "data": data,
        }
    except Exception as exc:
        return {"name": name, "url": url, "ok": False, "status": 0, "error": str(exc)[:140]}


# ---------------- Realistic Enterprise OpenAPI Fixtures (TRAIN ONLY: K8s, AWS, Stripe, Jira, Slack, Elasticsearch, GraphQL, GitHub Actions, OpenTelemetry, Terraform) ----------------

def _build_train_enterprise_fixtures(rng: random.Random) -> list[dict[str, Any]]:
    fixtures: list[dict[str, Any]] = []

    # 1. Kubernetes Pods list
    for v in range(6):
        pods = []
        for i in range(18 + v * 3):
            phase = rng.choice(["Running", "Running", "Running", "Pending", "CrashLoopBackOff", "Succeeded", "Failed"])
            ns = rng.choice(["prod-api", "prod-worker", "staging", "kube-system", "observability"])
            restarts = rng.choice([0, 0, 0, 1, 3, 14, 42]) if phase != "Running" else rng.choice([0, 0, 1, 2])
            pods.append({
                "apiVersion": "v1",
                "kind": "Pod",
                "metadata": {
                    "name": f"svc-{rng.choice(['auth','billing','search','ingest','router'])}-{i:02d}-{rng.randint(100,999)}",
                    "namespace": ns,
                    "uid": f"uid-{v}-{i}-{rng.randint(10000,99999)}",
                    "resourceVersion": str(rng.randint(1000000, 9999999)),
                    "creationTimestamp": f"2026-12-{rng.randint(1,28):02d}T{rng.randint(0,23):02d}:15:00Z",
                    "labels": {"app": f"svc-{i%5}", "tier": rng.choice(["backend", "edge", "batch"]), "env": ns.split("-")[0]},
                    "annotations": {"kubectl.kubernetes.io/last-applied-configuration": "x" * 220, "prometheus.io/scrape": "true"},
                },
                "spec": {
                    "nodeName": f"ip-10-0-{rng.randint(1,4)}-{rng.randint(10,200)}.ec2.internal",
                    "serviceAccountName": "default",
                    "restartPolicy": "Always",
                    "containers": [
                        {
                            "name": "main",
                            "image": f"ghcr.io/acme/svc:v{rng.randint(1,4)}.{rng.randint(0,12)}.{rng.randint(0,9)}",
                            "resources": {"limits": {"cpu": f"{rng.choice([500,1000,2000])}m", "memory": f"{rng.choice([256,512,1024,2048])}Mi"}},
                            "env": [{"name": f"VAR_{j}", "value": f"val_{rng.randint(100,999)}"} for j in range(4)],
                        }
                    ],
                },
                "status": {
                    "phase": phase,
                    "podIP": f"10.244.{rng.randint(0,8)}.{rng.randint(2,250)}" if phase != "Pending" else None,
                    "containerStatuses": [
                        {
                            "name": "main",
                            "ready": phase == "Running",
                            "restartCount": restarts,
                            "state": {"running": {"startedAt": "2026-12-20T01:00:00Z"}} if phase == "Running" else {"waiting": {"reason": phase}},
                        }
                    ] if phase != "Pending" else None,
                },
            })
        fixtures.append({"name": f"k8s_pods_{v}", "source": "fixture_k8s", "data": {"apiVersion": "v1", "kind": "PodList", "metadata": {"resourceVersion": "999888"}, "items": pods}})

    # 2. AWS EC2 DescribeInstances
    for v in range(5):
        resv = []
        for r in range(8 + v * 2):
            insts = []
            for i in range(2):
                state = rng.choice(["running", "running", "stopped", "terminated", "pending"])
                insts.append({
                    "InstanceId": f"i-0{rng.randint(10**9, 9*10**9):x}",
                    "InstanceType": rng.choice(["t3.medium", "c6i.2xlarge", "g5.xlarge", "r6g.large", "m6i.large"]),
                    "State": {"Code": 16 if state == "running" else 80, "Name": state},
                    "PublicIpAddress": f"54.{rng.randint(10,250)}.{rng.randint(1,250)}.{rng.randint(1,250)}" if state == "running" else None,
                    "PrivateIpAddress": f"172.31.{rng.randint(1,50)}.{rng.randint(1,250)}",
                    "Placement": {"AvailabilityZone": rng.choice(["us-east-1a", "us-east-1b", "us-west-2a", "eu-central-1a"])},
                    "LaunchTime": f"2026-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}T12:00:00+00:00",
                    "SecurityGroups": [{"GroupId": f"sg-{rng.randint(1000,9999)}", "GroupName": "web-sg"}],
                    "Tags": [{"Key": "Name", "Value": f"node-{r}-{i}"}, {"Key": "Owner", "Value": rng.choice(["platform", "ml", "data", "sec"])}],
                    "BlockDeviceMappings": [{"DeviceName": "/dev/xvda", "Ebs": {"VolumeId": f"vol-{rng.randint(1000,9999)}", "Status": "attached"}}],
                    "Monitoring": {"State": rng.choice(["enabled", "disabled"])},
                    "NetworkInterfaces": [{"Description": "x" * 180, "MacAddress": "02:ab:cd:ef:01:02"}],
                })
            resv.append({"ReservationId": f"r-{r}{v}", "OwnerId": "123456789012", "Instances": insts})
        fixtures.append({"name": f"aws_ec2_{v}", "source": "fixture_aws", "data": {"Reservations": resv}})

    # 3. Stripe Charges / Invoices
    for v in range(6):
        charges = []
        for i in range(25 + v * 3):
            status = rng.choice(["succeeded", "succeeded", "succeeded", "failed", "pending"])
            cur = rng.choice(["usd", "usd", "eur", "gbp"])
            charges.append({
                "id": f"ch_{v}{i:02d}{rng.randint(1000,9999)}",
                "object": "charge",
                "amount": rng.choice([1900, 4900, 9900, 29900, 149900, 4500]),
                "amount_refunded": rng.choice([0, 0, 0, 1900]),
                "currency": cur,
                "paid": status == "succeeded",
                "status": status,
                "failure_code": "card_declined" if status == "failed" else None,
                "failure_message": "Your card was declined." if status == "failed" else None,
                "customer": f"cus_{rng.randint(10000,99999)}",
                "billing_details": {"address": {"city": rng.choice(["SF", "NYC", "London", "Berlin"]), "country": rng.choice(["US", "GB", "DE"]), "line1": "123 Main St " * 6}, "email": f"buyer{i}@example.org", "name": f"Customer {i}"},
                "payment_method_details": {"type": "card", "card": {"brand": rng.choice(["visa", "mastercard", "amex"]), "last4": f"{rng.randint(1000,9999)}", "exp_month": rng.randint(1,12), "exp_year": 2029}},
                "metadata": {"plan": rng.choice(["pro", "team", "enterprise", "starter"]), "invoice_ref": f"INV-{i:04d}"},
                "receipt_url": f"https://pay.stripe.com/receipts/{v}_{i}",
                "created": 1760000000 + i * 3600,
                "livemode": True,
            })
        fixtures.append({"name": f"stripe_charges_{v}", "source": "fixture_stripe", "data": {"object": "list", "url": "/v1/charges", "has_more": rng.choice([True, False]), "data": charges}})

    # 4. Jira Issues search
    for v in range(6):
        issues = []
        for i in range(20 + v * 2):
            priority = rng.choice(["Highest", "High", "Medium", "Low"])
            status = rng.choice(["In Progress", "To Do", "Done", "Blocked", "In Review"])
            issues.append({
                "expand": "operations,versionedRepresentations,editmeta,changelog,renderedFields",
                "id": str(10000 + v * 100 + i),
                "self": f"https://acme.atlassian.net/rest/api/3/issue/ENG-{i+100}",
                "key": f"ENG-{v*100 + i}",
                "fields": {
                    "summary": f"Fix latency regression in subsystem {rng.choice(['cache','auth','queue','sync','ui'])} #{i}",
                    "description": {"type": "doc", "version": 1, "content": [{"type": "paragraph", "content": [{"type": "text", "text": "Detailed reproduction steps. " * 14}]}]},
                    "status": {"name": status, "statusCategory": {"key": "done" if status == "Done" else "indeterminate"}},
                    "priority": {"id": str(rng.randint(1,4)), "name": priority},
                    "issuetype": {"name": rng.choice(["Bug", "Task", "Story", "Epic"]), "subtask": False},
                    "assignee": {"displayName": rng.choice(["Alice Kim", "Bob Patel", "Maya Chen", "Dan Ortiz"]), "emailAddress": f"dev{i%4}@acme.dev"} if rng.random() > 0.2 else None,
                    "reporter": {"displayName": "PM Bot", "emailAddress": "bot@acme.dev"},
                    "labels": rng.sample(["backend", "p0", "regression", "perf", "customer", "tech-debt"], k=rng.randint(0, 3)),
                    "created": f"2026-11-{rng.randint(1,28):02d}T09:00:00.000+0000",
                    "updated": f"2026-12-{rng.randint(1,28):02d}T16:30:00.000+0000",
                    "customfield_10016": rng.choice([1, 2, 3, 5, 8, 13, None]),
                },
            })
        fixtures.append({"name": f"jira_search_{v}", "source": "fixture_jira", "data": {"startAt": 0, "maxResults": 50, "total": len(issues) + 40, "issues": issues}})

    # 5. Slack conversations.history
    for v in range(5):
        msgs = []
        for i in range(30):
            msgs.append({
                "type": "message",
                "user": f"U0{rng.randint(100,108)}",
                "text": f"Deploy update #{i}: service {rng.choice(['api','db','edge','ml'])} status={rng.choice(['ok','degraded','retrying'])} " + ("context " * 18),
                "ts": f"1766{rng.randint(100000,999999)}.{rng.randint(100000,999999)}",
                "thread_ts": f"1766{rng.randint(100000,999999)}.000001" if rng.random() < 0.35 else None,
                "reply_count": rng.randint(1, 14) if rng.random() < 0.35 else 0,
                "reactions": [{"name": rng.choice(["thumbsup", "eyes", "rocket", "warning"]), "count": rng.randint(1, 9), "users": ["U01", "U02"]}] if rng.random() < 0.5 else None,
                "client_msg_id": f"msg-{v}-{i}",
                "team": "T01ACME",
                "blocks": [{"type": "rich_text", "block_id": f"b{i}", "elements": [{"type": "rich_text_section", "elements": [{"type": "text", "text": "verbose block payload " * 6}]}]}],
            })
        fixtures.append({"name": f"slack_history_{v}", "source": "fixture_slack", "data": {"ok": True, "has_more": True, "pin_count": 2, "messages": msgs}})

    # 6. Elasticsearch / OpenTelemetry / GitHub Actions / Special-Key OData
    for v in range(5):
        hits = []
        for i in range(25):
            hits.append({
                "_index": f"logs-prod-2026.12.{rng.randint(1,28):02d}",
                "_id": f"doc_{v}_{i}",
                "_score": round(rng.uniform(0.5, 12.0), 3),
                "_source": {
                    "@timestamp": f"2026-12-28T{rng.randint(0,23):02d}:{rng.randint(0,59):02d}:12Z",
                    "log.level": rng.choice(["INFO", "INFO", "WARN", "ERROR", "FATAL"]),
                    "service.name": rng.choice(["gateway", "checkout", "indexer", "worker"]),
                    "http.status_code": rng.choice([200, 200, 201, 400, 404, 500, 502, 503]),
                    "trace.id": f"tr{rng.randint(100000,999999)}",
                    "duration_ms": rng.randint(4, 9500),
                    "message": f"Request finished with status code; stack detail " + ("frame() " * 22),
                    "host": {"hostname": f"prod-{i%6}", "ip": f"10.0.1.{i+10}", "os": "linux"},
                    "headers": {"content-type": "application/json", "user-agent": "kube-probe/1.30"},
                },
            })
        fixtures.append({"name": f"es_logs_{v}", "source": "fixture_elasticsearch", "data": {"took": 18, "timed_out": False, "hits": {"total": {"value": 4820, "relation": "eq"}, "hits": hits}}})

    for v in range(5):
        runs = []
        for i in range(22):
            concl = rng.choice(["success", "success", "failure", "cancelled", "timed_out", None])
            runs.append({
                "id": 900000 + v * 100 + i,
                "name": rng.choice(["CI", "Build & Release", "E2E Tests", "Lint", "Docker Publish"]),
                "head_branch": rng.choice(["main", "feat/cache", "fix/timeout", "release/v2"]),
                "head_sha": f"{rng.randint(10**11, 9*10**11):x}",
                "run_number": 500 + i,
                "event": rng.choice(["push", "pull_request", "schedule"]),
                "status": "completed" if concl else "in_progress",
                "conclusion": concl,
                "html_url": f"https://github.com/org/repo/actions/runs/{900000+i}",
                "created_at": f"2026-12-{rng.randint(1,28):02d}T10:00:00Z",
                "updated_at": f"2026-12-{rng.randint(1,28):02d}T10:12:00Z",
                "actor": {"login": rng.choice(["alice", "bob", "charlie", "dependabot[bot]"]), "avatar_url": "https://avatars.example/u/1", "node_id": "MDQ6VXNlcjE="},
                "repository": {"full_name": "org/repo", "description": "x" * 200, "private": False},
            })
        fixtures.append({"name": f"gh_actions_{v}", "source": "fixture_gha", "data": {"total_count": 520, "workflow_runs": runs}})

    return fixtures


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ok_records: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []

    print(f"[scrape] Fetching {len(LIVE_API_SPECS)} live public REST API endpoints...")
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(_fetch_one, name, url): name for name, url in LIVE_API_SPECS}
        for fut in as_completed(futs):
            res = fut.result()
            if res["ok"]:
                rec = {
                    "name": res["name"],
                    "source": "live_api",
                    "url": res["url"],
                    "bytes": res["bytes"],
                    "sha256": res["sha256"],
                    "data": res["data"],
                }
                ok_records.append(rec)
            else:
                failed.append({"name": res["name"], "url": res["url"], "error": res.get("error", "")})

    # Add enterprise OpenAPI fixtures (TRAIN ONLY — strictly excludes the 12 OOD APIs)
    rng = random.Random(20261229)
    fixtures = _build_train_enterprise_fixtures(rng)
    for fx in fixtures:
        raw = json.dumps(fx["data"], ensure_ascii=False, separators=(",", ":"))
        ok_records.append({
            "name": fx["name"],
            "source": fx["source"],
            "url": "",
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16],
            "data": fx["data"],
        })

    # Persist compact JSONL (one payload per line)
    out_path = OUT_DIR / "train_api_payloads.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for rec in sorted(ok_records, key=lambda r: r["name"]):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    live_ok = [r for r in ok_records if r["source"] == "live_api"]
    summary = {
        "live_requested": len(LIVE_API_SPECS),
        "live_succeeded": len(live_ok),
        "live_failed": len(failed),
        "enterprise_fixtures": len(fixtures),
        "total_payloads": len(ok_records),
        "total_bytes": sum(r["bytes"] for r in ok_records),
        "failed_endpoints": failed[:20],
    }
    (OUT_DIR / "scrape_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
