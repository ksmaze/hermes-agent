"""Tests for per-job fallback_providers support in cron jobs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest


@pytest.fixture()
def tmp_cron_dir(tmp_path, monkeypatch):
    monkeypatch.setattr("cron.jobs.CRON_DIR", tmp_path / "cron")
    monkeypatch.setattr("cron.jobs.JOBS_FILE", tmp_path / "cron" / "jobs.json")
    monkeypatch.setattr("cron.jobs.OUTPUT_DIR", tmp_path / "cron" / "output")
    return tmp_path


class TestCreateJobFallbackProviders:
    def test_create_job_persists_normalized_fallback_providers(self, tmp_cron_dir):
        from cron.jobs import create_job, get_job

        job = create_job(
            prompt="hello",
            schedule="every 1h",
            fallback_providers=[
                {
                    "provider": " custom-provider ",
                    "model": " model-a ",
                    "base_url": "http://localhost:9000/v1/",
                    "api_key": " secret ",
                    "key_env": " TEST_KEY ",
                }
            ],
        )
        stored = get_job(job["id"])

        assert stored["fallback_providers"] == [
            {
                "provider": "custom-provider",
                "model": "model-a",
                "base_url": "http://localhost:9000/v1",
                "api_key": "secret",
                "key_env": "TEST_KEY",
            }
        ]

    def test_create_job_without_fallbacks_omits_field(self, tmp_cron_dir):
        from cron.jobs import create_job, get_job

        job = create_job(prompt="hello", schedule="every 1h")
        stored = get_job(job["id"])

        assert "fallback_providers" not in stored

    def test_create_job_empty_fallbacks_preserves_explicit_override(self, tmp_cron_dir):
        from cron.jobs import create_job, get_job

        job = create_job(
            prompt="hello",
            schedule="every 1h",
            fallback_providers=[],
        )
        stored = get_job(job["id"])

        assert stored["fallback_providers"] == []


class TestCronjobToolFallbackProviders:
    def test_create_and_update_round_trip(self, tmp_cron_dir):
        from tools.cronjob_tools import cronjob

        created = json.loads(
            cronjob(
                action="create",
                prompt="hello",
                schedule="every 1h",
                fallback_providers=[
                    {"provider": "job-provider", "model": "job-model"}
                ],
            )
        )
        assert created["success"] is True
        assert created["job"]["fallback_providers"] == [
            {"provider": "job-provider", "model": "job-model"}
        ]

        updated = json.loads(
            cronjob(
                action="update",
                job_id=created["job_id"],
                fallback_providers=[],
            )
        )
        assert updated["success"] is True
        assert updated["job"]["fallback_providers"] == []

        listing = json.loads(cronjob(action="list"))
        assert listing["jobs"][0]["fallback_providers"] == []


class TestRunJobFallbackProviders:
    """Per-job fallback_providers precedence, exercised on the scheduler's resolver."""

    def test_uses_job_specific_fallbacks_over_global(self):
        import cron.scheduler as sched

        cfg = {"fallback_providers": [{"provider": "global-provider", "model": "global-model"}]}
        job = {
            "id": "job1",
            "name": "job1",
            "fallback_providers": [{"provider": "job-provider", "model": "job-model"}],
        }
        assert sched._job_fallback_chain(job, cfg) == [
            {"provider": "job-provider", "model": "job-model"}
        ]

    def test_empty_job_fallbacks_disable_global(self):
        import cron.scheduler as sched

        cfg = {"fallback_providers": [{"provider": "global-provider", "model": "global-model"}]}
        job = {"id": "job2", "name": "job2", "fallback_providers": []}
        assert sched._job_fallback_chain(job, cfg) == []

    def test_unpinned_job_inherits_global_chain(self):
        import cron.scheduler as sched

        cfg = {"fallback_providers": [{"provider": "global-provider", "model": "global-model"}]}
        job = {"id": "job3", "name": "job3"}
        assert sched._job_fallback_chain(job, cfg) == [
            {"provider": "global-provider", "model": "global-model"}
        ]
