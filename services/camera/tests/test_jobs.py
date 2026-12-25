"""Jobs over many events, with temporary folders and invented reports. No camera, video or share."""

import asyncio
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from asgi import call
from haven_camera import jobs as bulk
from haven_camera import live
from test_index import local, report


class Queue(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.seen = []
        self.gate = asyncio.Event()
        self.gate.set()

        async def work(name, job):
            await self.gate.wait()
            self.seen.append((job.action, name))
            if name.startswith("bad"):
                return "failed", "failed", "It broke."
            if name.startswith("skip"):
                return "skipped", "recording", "being recorded"
            if name.startswith("boom"):
                raise RuntimeError("unexpected")
            return "ok", "done", None

        self.tries = {}

        async def busy(name, job):
            self.tries[name] = self.tries.get(name, 0) + 1
            if name == "later" and self.tries[name] == 2:
                return "ok", "done", None
            return "busy", "busy", "in use by the worker"

        self.jobs = bulk.Jobs({"delete": work, "judge": work, "busy": busy}, log=lambda *a: None, busy_wait_s=0.01)

    async def asyncSetUp(self):
        self.task = asyncio.create_task(self.jobs.forever())
        self.addCleanup(self.task.cancel)

    async def finished(self, job):
        for _ in range(500):
            if job.state in ("done", "stopped"):
                return job.shown()
            await asyncio.sleep(0.01)
        self.fail("the job did not finish")

    async def test_a_job_counts_every_event_and_lists_the_failures(self):
        job = self.jobs.submit("delete", ["a", "bad1", "skip1", "b", "boom", "bad2"], about={"selection": "ids"})
        self.assertEqual((job.shown()["state"], job.shown()["running"], job.shown()["total"]), ("waiting", True, 6))
        found = await self.finished(job)
        self.assertEqual((found["state"], found["running"], found["done"], found["ok"], found["left"]), ("done", False, 6, 2, 0))
        self.assertEqual(found["results"], {"done": 2, "failed": 3, "recording": 1})
        self.assertEqual(found["skipped"], {"recording": 1})
        self.assertEqual((found["failures"], [f["id"] for f in found["failed"]]), (3, ["bad1", "boom", "bad2"]))
        self.assertEqual(found["failed"][0]["reason"], "It broke.")
        self.assertEqual(found["failed"][1]["reason"], "RuntimeError")  # one event never ends the job
        self.assertEqual((job.touched, found["selection"]), (["a", "b"], "ids"))
        self.assertTrue(found["started_at"] and found["finished_at"])
        self.assertEqual(self.jobs.get(job.id), job)
        self.assertIsNone(self.jobs.get("nope"))

    async def test_one_at_a_time_and_a_small_queue(self):
        self.gate.clear()
        first = self.jobs.submit("delete", ["a", "b"])
        await asyncio.sleep(0.02)
        waiting = [self.jobs.submit("judge", [f"x{n}"]) for n in range(bulk.MAX_WAITING)]
        with self.assertRaises(bulk.Full):
            self.jobs.submit("delete", ["z"])
        with self.assertRaises(KeyError):
            self.jobs.submit("format", ["z"])
        state = self.jobs.state()
        self.assertEqual((state["running"]["id"], state["waiting"], state["last"]), (first.id, bulk.MAX_WAITING, None))
        self.gate.set()
        for job in (first, *waiting):
            await self.finished(job)
        self.assertEqual(self.seen, [("delete", "a"), ("delete", "b"), *[("judge", f"x{n}") for n in range(bulk.MAX_WAITING)]])
        self.assertEqual([j["id"] for j in self.jobs.listed()], [j.id for j in reversed((first, *waiting))])
        state = self.jobs.state()
        self.assertEqual((state["running"], state["waiting"], state["last"]["id"]), (None, 0, waiting[-1].id))

    async def test_stop_ends_it_between_two_events(self):
        self.gate.clear()
        job = self.jobs.submit("delete", ["a", "b", "c", "d"])
        later = self.jobs.submit("delete", ["e"])
        await asyncio.sleep(0.02)
        self.jobs.stop(job.id)
        self.assertEqual(self.jobs.stop(later.id).state, "stopped")  # never began
        self.gate.set()
        found = await self.finished(job)
        self.assertEqual((found["state"], found["done"], found["left"], job.touched), ("stopped", 1, 3, ["a"]))
        self.assertIn("Stopped", found["stopped"])
        self.assertEqual(self.seen, [("delete", "a")])  # the event in hand is finished, nothing after it
        self.assertIsNone(self.jobs.stop("nope"))
        self.assertEqual(later.shown()["done"], 0)

    async def test_an_event_in_use_is_tried_again_then_skipped(self):
        job = self.jobs.submit("busy", ["later", "never"])
        found = await self.finished(job)
        self.assertEqual(self.tries, {"later": 2, "never": bulk.BUSY_TRIES})
        self.assertEqual((found["ok"], found["skipped"], found["failures"]), (1, {"busy": 1}, 0))

    async def test_old_jobs_are_forgotten(self):
        made = []
        for n in range(bulk.KEPT + 8):
            made.append(self.jobs.submit("delete", [f"e{n}"]))
            await self.finished(made[-1])
        self.assertIsNone(self.jobs.get(made[0].id))
        self.assertIsNotNone(self.jobs.get(made[-1].id))
        self.assertLessEqual(len(self.jobs.listed()), bulk.KEPT + bulk.MAX_WAITING + 1)


class Worker(unittest.IsolatedAsyncioTestCase):
    """The job routes of the worker on local events."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        for name, value in (("EVENTS", self.tmp / "events"), ("MEDIA", self.tmp), ("TRASH_HOURS", 24.0)):
            patch = mock.patch.object(live, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        live.EVENTS.mkdir()
        self.names = []
        for n in range(30):
            name = f"20270112-00{n:02d}00-{'front' if n % 3 else 'yard'}"
            self.names.append(name)
            local(live.EVENTS, report(name, people=[{"who": "unknown"}], level="notable") if n % 10 == 0
                  else report(name, vehicles=1, tags=("on_street",)))
        self.state = live.State()
        self.state.bulk.busy_wait_s = 0.01
        self.app = live.build_app(self.state)

    async def asyncSetUp(self):
        self.task = asyncio.create_task(self.state.bulk.forever())
        self.addCleanup(self.task.cancel)

    async def ask(self, method, path, body=None):
        status, _, found = await call(self.app, method, path, "", body)
        return status, found

    async def job(self, body, status=200):
        got, found = await self.ask("POST", "/jobs", body)
        self.assertEqual(got, status, found)
        if status != 200:
            return found
        for _ in range(1000):
            got, now = await self.ask("GET", f"/jobs/{found['id']}")
            if not now["running"]:
                return now
            await asyncio.sleep(0.01)
        self.fail("the job did not finish")

    async def listed(self):
        return [row["id"] for row in (await self.ask("GET", "/events/page"))[1]["events"]]

    async def test_delete_by_filter_less_some_then_undo_by_job(self):
        quiet = [n for i, n in enumerate(self.names) if i % 10]
        spared = quiet[:2]
        done = await self.job({"action": "delete", "filter": {"level": "none"}, "except": spared})
        self.assertEqual((done["state"], done["total"], done["ok"], done["results"]), ("done", 25, 25, {"deleted": 25}))
        self.assertEqual((done["selection"], done["failed"], done["skipped"]), ("filter", [], {}))
        left = await self.listed()
        self.assertEqual(sorted(left), sorted([*spared, *[n for i, n in enumerate(self.names) if i % 10 == 0]]))
        trashed = (await self.ask("GET", "/trash"))[1]
        self.assertEqual((trashed["events"], len(trashed["rows"])), (25, 25))
        health = (await self.ask("GET", "/health"))[1]
        self.assertEqual((health["jobs"]["running"], health["jobs"]["last"]["id"], health["trash"]["events"]), (None, done["id"], 25))
        # Undo: everything that job moved comes back.
        back = await self.job({"action": "restore", "job": done["id"]})
        self.assertEqual((back["total"], back["ok"], back["results"], back["of"]), (25, 25, {"restored": 25}, done["id"]))
        self.assertEqual(sorted(await self.listed()), sorted(self.names))
        self.assertEqual((await self.ask("GET", "/trash"))[1]["rows"], [])
        self.assertEqual((await self.ask("GET", "/jobs"))[1]["jobs"][0]["id"], back["id"])

    async def test_delete_by_ids_skips_and_reports_what_it_could_not_do(self):
        self.state.archiving = self.names[1]  # being moved to the share for the whole job
        with mock.patch.object(bulk, "BUSY_TRIES", 2):
            done = await self.job({"action": "delete", "ids": [self.names[0], self.names[1], "20270101-000000-nope", self.names[2]]})
        self.assertEqual((done["total"], done["ok"], done["skipped"]), (3, 2, {"busy": 1}))  # an unknown id is not an event
        self.assertEqual(done["selection"], "ids")
        self.assertIn(self.names[1], await self.listed())
        self.state.archiving = None
        # Some of them, then remove all of Recently deleted for good.
        some = await self.job({"action": "restore", "ids": [self.names[0], self.names[5]]})
        self.assertEqual((some["total"], some["ok"]), (1, 1))  # only what is in Recently deleted
        gone = await self.job({"action": "purge", "all": True})
        self.assertEqual((gone["total"], gone["results"]), (1, {"removed": 1}))
        self.assertFalse((self.tmp / "trash" / "events" / self.names[2]).exists())
        self.assertEqual(len(await self.listed()), 29)

    async def test_mark_right_keeps_a_note_and_skips_what_is_marked(self):
        noted, marked, unjudged = self.names[1], self.names[2], self.names[4]
        for name, change in ((noted, {"feedback": {"right": False, "note": "the neighbour's van"}}),
                             (marked, {"feedback": {"right": True, "note": ""}}), (unjudged, {"verdict": None})):
            path = live.EVENTS / name / "event.json"
            data = json.loads(path.read_text())
            data.update(change)
            if change.get("verdict", 0) is None:
                data.pop("verdict")
            path.write_text(json.dumps(data))
        done = await self.job({"action": "right", "ids": [noted, marked, unjudged, self.names[5]]})
        self.assertEqual((done["ok"], done["results"]), (2, {"marked": 2, "already_right": 1, "no_verdict": 1}))
        self.assertEqual(done["skipped"], {"already_right": 1, "no_verdict": 1})
        said = json.loads((live.EVENTS / noted / "event.json").read_text())["feedback"]
        self.assertEqual((said["right"], said["note"]), (True, "the neighbour's van"))
        self.assertNotIn("feedback", json.loads((live.EVENTS / unjudged / "event.json").read_text()))
        rows = (await call(self.app, "GET", "/events", "limit=500"))[2]
        self.assertEqual(sum(1 for r in rows if (r.get("feedback") or {}).get("right") is True), 3)

    async def test_judge_again_goes_through_the_one_judge_and_gives_up_on_a_silent_model(self):
        answers = iter(["ruled", "judged", "no_verdict", "unavailable", "skipped"])

        async def judge(state, name, force=False):
            self.assertTrue(force)
            return next(answers)

        with mock.patch.object(live, "judge_event", judge):
            done = await self.job({"action": "judge", "ids": self.names[:5]})
        self.assertEqual((done["ok"], done["failures"], done["skipped"]), (2, 1, {"unavailable": 1, "skipped": 1}))
        self.assertEqual(done["failed"][0]["reason"], "The model gave no verdict.")

        async def silent(state, name, force=False):
            state.unanswered += 1
            return "no_verdict"

        with mock.patch.object(live, "judge_event", silent):
            done = await self.job({"action": "judge", "filter": {}})
        self.assertEqual((done["state"], done["done"], done["left"]), ("stopped", live.VERDICT_GIVE_UP + 1, 30 - live.VERDICT_GIVE_UP - 1))
        self.assertIn("not answering", done["stopped"])
        with mock.patch.object(live, "VERDICT", False):
            self.assertEqual((await self.ask("POST", "/jobs", {"action": "judge", "ids": self.names[:2]}))[0], 409)

    async def test_what_a_job_cannot_be(self):
        for body in ({"action": "format", "ids": []}, {"action": "delete"}, {"action": "delete", "ids": "all"},
                     {"action": "restore"}, {"action": "purge", "all": "yes"}):
            self.assertEqual((await self.ask("POST", "/jobs", body))[0], 422, body)
        self.assertEqual((await self.ask("POST", "/jobs", {"action": "restore", "job": "nope"}))[0], 404)
        self.assertEqual((await self.ask("GET", "/jobs/nope"))[0], 404)
        self.assertEqual((await self.ask("POST", "/jobs/nope/stop"))[0], 404)
        empty = await self.job({"action": "delete", "filter": {"level": "concern"}})
        self.assertEqual((empty["total"], empty["state"]), (0, "done"))
        self.assertEqual(len(await self.listed()), 30)

    async def test_a_stopped_delete_leaves_the_rest_and_can_be_undone(self):
        gate = asyncio.Event()
        real = live.delete_event

        async def slow(state, name):
            await gate.wait()
            return await real(state, name)

        with mock.patch.object(live, "delete_event", slow):
            status, started = await self.ask("POST", "/jobs", {"action": "delete", "filter": {}})
            self.assertEqual((status, started["total"], started["running"]), (200, 30, True))
            await asyncio.sleep(0.02)
            self.assertEqual((await self.ask("POST", f"/jobs/{started['id']}/stop"))[0], 200)
            gate.set()
            for _ in range(200):
                now = (await self.ask("GET", f"/jobs/{started['id']}"))[1]
                if not now["running"]:
                    break
                await asyncio.sleep(0.01)
        self.assertEqual((now["state"], now["done"], now["left"]), ("stopped", 1, 29))
        self.assertEqual(len(await self.listed()), 29)
        back = await self.job({"action": "restore", "job": started["id"]})
        self.assertEqual((back["ok"], len(await self.listed())), (1, 30))


if __name__ == "__main__":
    unittest.main()
