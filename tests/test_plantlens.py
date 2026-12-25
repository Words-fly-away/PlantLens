"""PlantLens 自动化回归与安全测试套件（42 条用例，覆盖验收标准表 2-6：≥40 条回归 + 12 条安全/边界用例）。

运行方式：
  python -m unittest tests/test_plantlens.py -v
"""
from __future__ import annotations

import asyncio
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("PLANTLENS_AUTOLEARN_ON_REVIEW", "0")

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
API_DIR = REPO_ROOT / "api"
sys.path.insert(0, str(API_DIR))

from db import PlantLensDB  # noqa: E402
from decision import decide, split_classes  # noqa: E402
import main as api_main  # noqa: E402
from preprocess import preprocess  # noqa: E402


def _make_jpeg(w: int = 320, h: int = 240, color: tuple[int, int, int] = (60, 160, 80)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, format="JPEG")
    return buf.getvalue()


def _make_png(w: int = 300, h: int = 300) -> bytes:
    buf = io.BytesIO()
    Image.new("RGBA", (w, h), (120, 180, 90, 255)).save(buf, format="PNG")
    return buf.getvalue()


class _FakeUpload:
    def __init__(self, data: bytes, filename: str = "sample.jpg"):
        self._data = data
        self.filename = filename

    async def read(self) -> bytes:
        return self._data


class TestClassesAndHealth(unittest.TestCase):
    """1. 健康检查与 20 类百科校验（5 条）"""

    def test_01_health_returns_200_ok(self):
        resp = api_main.health()
        self.assertEqual(resp.status_code, 200)
        body = json.loads(resp.body)
        self.assertEqual(body["status"], "ok")
        self.assertTrue(body["model"]["loaded"])

    def test_02_classes_count_is_22(self):
        spec = api_main.get_classes()
        self.assertEqual(len(spec["classes"]), 22)

    def test_03_plant_and_neg_split(self):
        plants, negs = split_classes(api_main.SPEC["classes"])
        self.assertEqual(len(plants), 20)
        self.assertEqual(len(negs), 2)

    def test_04_every_plant_has_encyclopedia_fields(self):
        plants, _ = split_classes(api_main.SPEC["classes"])
        for p in plants:
            for key in ("zh", "sci", "family", "bloom", "features", "similar", "habitat"):
                self.assertTrue(p.get(key), f"植物 {p.get('zh')} 缺少字段 {key}")

    def test_05_frontend_encyclopedia_matches_backend(self):
        front = json.loads((REPO_ROOT / "docs" / "data" / "encyclopedia.json").read_text(encoding="utf-8"))
        self.assertEqual(len(front["classes"]), len(api_main.SPEC["classes"]))


class TestPreprocess(unittest.TestCase):
    """2. 图像预处理与边界输入测试（6 条）"""

    def test_06_jpeg_output_shape_and_dtype(self):
        t = preprocess(_make_jpeg(400, 300))
        self.assertEqual(t.shape, (1, 3, 256, 256))
        self.assertEqual(t.dtype, np.float32)

    def test_07_png_rgba_converted_to_rgb(self):
        t = preprocess(_make_png(280, 280))
        self.assertEqual(t.shape, (1, 3, 256, 256))

    def test_08_tall_portrait_image(self):
        t = preprocess(_make_jpeg(180, 600))
        self.assertEqual(t.shape, (1, 3, 256, 256))

    def test_09_wide_panorama_image(self):
        t = preprocess(_make_jpeg(900, 150))
        self.assertEqual(t.shape, (1, 3, 256, 256))

    def test_10_tiny_image_upscaled_safely(self):
        t = preprocess(_make_jpeg(32, 32))
        self.assertEqual(t.shape, (1, 3, 256, 256))

    def test_11_corrupted_bytes_raises(self):
        with self.assertRaises(Exception):
            preprocess(b"not-an-image-at-all")


class TestDecisionLogic(unittest.TestCase):
    """3. 拒识判定 4 条规则与边界测试（7 条）"""

    def setUp(self):
        self.classes = api_main.SPEC["classes"]

    def _probs(self, mapping: dict[int, float]) -> np.ndarray:
        arr = np.full(22, 0.001, dtype=np.float32)
        for k, v in mapping.items():
            arr[k] = v
        arr /= arr.sum()
        return arr

    def test_12_high_confidence_plant_accepted(self):
        res = decide(self._probs({0: 0.92}), self.classes, threshold=0.6)
        self.assertFalse(res["is_other"])
        self.assertEqual(res["label"], 0)
        self.assertEqual(res["label_zh"], "银杏")

    def test_13_screenshot_negative_dominates(self):
        res = decide(self._probs({20: 0.85, 0: 0.1}), self.classes, threshold=0.6)
        self.assertTrue(res["is_other"])
        self.assertEqual(res["predicted_negative"], "手机截图")

    def test_14_other_plant_negative_dominates(self):
        res = decide(self._probs({21: 0.82, 3: 0.12}), self.classes, threshold=0.6)
        self.assertTrue(res["is_other"])
        self.assertEqual(res["predicted_negative"], "非目标植物")

    def test_15_below_threshold_rejected(self):
        res = decide(self._probs({2: 0.45, 3: 0.35, 4: 0.15}), self.classes, threshold=0.6)
        self.assertTrue(res["is_other"])
        self.assertIn("阈值", res["reason"])

    def test_16_small_margin_over_negative_rejected(self):
        arr = np.zeros(22, dtype=np.float32)
        arr[1] = 0.52
        arr[21] = 0.45
        arr[0] = 0.03
        res = decide(arr, self.classes, threshold=0.5, margin=0.15)
        self.assertTrue(res["is_other"])
        self.assertIn("领先负类", res["reason"])

    def test_17_top5_sorted_descending(self):
        res = decide(self._probs({4: 0.7, 5: 0.2, 6: 0.05}), self.classes, threshold=0.6)
        probs = [x["prob"] for x in res["top5"]]
        self.assertEqual(probs, sorted(probs, reverse=True))
        self.assertEqual(len(probs), 5)

    def test_18_exact_threshold_accepted(self):
        arr = np.zeros(22, dtype=np.float32)
        arr[14] = 0.62
        arr[15] = 0.30
        arr[21] = 0.08
        res = decide(arr, self.classes, threshold=0.6, margin=0.15)
        self.assertFalse(res["is_other"])
        self.assertEqual(res["label_zh"], "郁金香")


class TestDatabaseAndAPI(unittest.TestCase):
    """4. SQLite 持久化、历史筛选、反馈候选池与统计聚合测试（12 条）"""

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db = PlantLensDB(Path(self.tmpdir.name) / "test.db")
        self.orig_db = api_main.db
        self.orig_fb = api_main.FEEDBACK_DIR
        api_main.db = self.db
        api_main.FEEDBACK_DIR = Path(self.tmpdir.name) / "fb"

    def tearDown(self):
        api_main.db = self.orig_db
        api_main.FEEDBACK_DIR = self.orig_fb
        self.tmpdir.cleanup()

    def test_19_add_and_list_prediction(self):
        pid = self.db.add_prediction("rose.jpg", {"label": 2, "label_zh": "月季", "confidence": 0.95, "is_other": False, "elapsed_ms": 12.3, "top5": []})
        res = self.db.list_predictions()
        self.assertEqual(res["total"], 1)
        self.assertEqual(res["items"][0]["id"], pid)

    def test_20_filter_by_species(self):
        self.db.add_prediction("a.jpg", {"label": 0, "label_zh": "银杏", "confidence": 0.91, "is_other": False, "elapsed_ms": 11.0, "top5": []})
        self.db.add_prediction("b.jpg", {"label": 3, "label_zh": "荷花", "confidence": 0.88, "is_other": False, "elapsed_ms": 13.0, "top5": []})
        res = self.db.list_predictions(label_zh="荷花")
        self.assertEqual(res["total"], 1)
        self.assertEqual(res["items"][0]["filename"], "b.jpg")

    def test_21_filter_by_keyword(self):
        self.db.add_prediction("campus_lotus.jpg", {"label": 3, "label_zh": "荷花", "confidence": 0.9, "is_other": False, "elapsed_ms": 10.0, "top5": []})
        self.db.add_prediction("park_rose.jpg", {"label": 2, "label_zh": "月季", "confidence": 0.9, "is_other": False, "elapsed_ms": 10.0, "top5": []})
        res = self.db.list_predictions(q="lotus")
        self.assertEqual(res["total"], 1)

    def test_22_filter_by_date_range(self):
        self.db.add_prediction("today.jpg", {"label": 4, "label_zh": "向日葵", "confidence": 0.93, "is_other": False, "elapsed_ms": 11.0, "top5": []})
        res_empty = self.db.list_predictions(start_date="2099-01-01", end_date="2099-12-31")
        self.assertEqual(res_empty["total"], 0)

    def test_23_pagination_limit_and_offset(self):
        for i in range(5):
            self.db.add_prediction(f"img_{i}.jpg", {"label": 0, "label_zh": "银杏", "confidence": 0.9, "is_other": False, "elapsed_ms": 10.0, "top5": []})
        page = self.db.list_predictions(limit=2, offset=2)
        self.assertEqual(page["total"], 5)
        self.assertEqual(len(page["items"]), 2)

    def test_24_delete_prediction(self):
        pid = self.db.add_prediction("del.jpg", {"label": 1, "label_zh": "桂花", "confidence": 0.89, "is_other": False, "elapsed_ms": 12.0, "top5": []})
        self.assertTrue(self.db.delete_prediction(pid))
        self.assertFalse(self.db.delete_prediction(pid))

    def test_25_feedback_enters_candidate_pool_only(self):
        rec = self.db.add_feedback("img1.jpg", "樱花", note="花瓣缺口明显")
        self.assertEqual(rec["status"], "candidate_pool")
        self.assertEqual(self.db.stats()["feedback_count"], 1)

    def test_26_stats_aggregation(self):
        self.db.add_prediction("p1.jpg", {"label": 0, "label_zh": "银杏", "confidence": 0.9, "is_other": False, "elapsed_ms": 10.0, "top5": []})
        self.db.add_prediction("p2.jpg", {"label": -1, "label_zh": "暂未识别", "confidence": 0.4, "is_other": True, "elapsed_ms": 20.0, "top5": []})
        st = self.db.stats()
        self.assertEqual(st["total_predictions"], 2)
        self.assertEqual(st["recognized_count"], 1)
        self.assertEqual(st["rejected_count"], 1)
        self.assertAlmostEqual(st["recognition_rate"], 0.5)
        self.assertAlmostEqual(st["avg_elapsed_ms"], 15.0)

    def test_27_api_predict_end_to_end_persists(self):
        res = asyncio.run(api_main.predict(_FakeUpload(_make_jpeg(), "leaf.jpg")))
        self.assertIn("prediction_id", res)
        self.assertIn("confidence_hint", res)
        self.assertEqual(self.db.list_predictions()["total"], 1)

    def test_28_api_history_endpoint(self):
        asyncio.run(api_main.predict(_FakeUpload(_make_jpeg(), "flower.jpg")))
        out = api_main.get_history(label=None, q="flower", start_date=None, end_date=None, limit=10, offset=0)
        self.assertEqual(out["total"], 1)

    def test_29_api_feedback_endpoint_writes_db_and_jsonl(self):
        res = asyncio.run(api_main.feedback(image_id="flower.jpg", label="樱花", prediction_id="pid-1", note="测试"))
        self.assertTrue(res["queued"])
        self.assertEqual(res["status"], "candidate_pool")
        self.assertTrue((api_main.FEEDBACK_DIR / "candidates.jsonl").exists())

    def test_30_api_stats_endpoint(self):
        asyncio.run(api_main.predict(_FakeUpload(_make_jpeg(), "s.jpg")))
        st = api_main.get_stats(days=7)
        self.assertEqual(st["total_predictions"], 1)


class TestSecurityAndAbuseProtection(unittest.TestCase):
    """5. 安全、越权、注入与异常输入防护测试（12 条，对应合规验收标准）"""

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db = PlantLensDB(Path(self.tmpdir.name) / "sec.db")
        self.orig_db = api_main.db
        api_main.db = self.db

    def tearDown(self):
        api_main.db = self.orig_db
        self.tmpdir.cleanup()

    def test_31_empty_file_rejected_400(self):
        r = asyncio.run(api_main.predict(_FakeUpload(b"", "empty.jpg")))
        self.assertEqual(r.status_code, 400)

    def test_32_oversized_file_rejected_413(self):
        r = asyncio.run(api_main.predict(_FakeUpload(b"x" * (10 * 1024 * 1024 + 1), "big.jpg")))
        self.assertEqual(r.status_code, 413)

    def test_33_malformed_image_rejected_400(self):
        r = asyncio.run(api_main.predict(_FakeUpload(b"<script>alert(1)</script>", "xss.jpg")))
        self.assertEqual(r.status_code, 400)

    def test_34_path_traversal_filename_sanitized(self):
        res = asyncio.run(api_main.predict(_FakeUpload(_make_jpeg(), "../../etc/passwd.jpg")))
        item = self.db.list_predictions()["items"][0]
        self.assertNotIn("..", item["filename"])
        self.assertEqual(item["filename"], "passwd.jpg")

    def test_35_sql_injection_in_history_label_safe(self):
        self.db.add_prediction("ok.jpg", {"label": 0, "label_zh": "银杏", "confidence": 0.9, "is_other": False, "elapsed_ms": 10.0, "top5": []})
        out = api_main.get_history(label="' OR '1'='1", q=None, start_date=None, end_date=None, limit=50, offset=0)
        self.assertEqual(out["total"], 0)

    def test_36_sql_injection_in_history_search_safe(self):
        out = api_main.get_history(label=None, q="%; DROP TABLE predictions; --", start_date=None, end_date=None, limit=50, offset=0)
        self.assertEqual(out["total"], 0)
        self.assertEqual(self.db.stats()["total_predictions"], 0)

    def test_37_invalid_start_date_rejected_400(self):
        r = api_main.get_history(label=None, q=None, start_date="2026/12/24", end_date=None, limit=50, offset=0)
        self.assertEqual(r.status_code, 400)

    def test_38_invalid_end_date_rejected_400(self):
        r = api_main.get_history(label=None, q=None, start_date=None, end_date="not-a-date", limit=50, offset=0)
        self.assertEqual(r.status_code, 400)

    def test_39_delete_invalid_id_pattern_rejected_400(self):
        r = api_main.delete_history("../evil;drop")
        self.assertEqual(r.status_code, 400)

    def test_40_delete_nonexistent_id_returns_404(self):
        r = api_main.delete_history("12345678-1234-1234-1234-1234567890ab")
        self.assertEqual(r.status_code, 404)

    def test_41_feedback_empty_label_rejected_400(self):
        r = asyncio.run(api_main.feedback(image_id="a.jpg", label="   ", prediction_id=None, note=None))
        self.assertEqual(r.status_code, 400)

    def test_42_feedback_empty_image_id_rejected_400(self):
        r = asyncio.run(api_main.feedback(image_id="   ", label="银杏", prediction_id=None, note=None))
        self.assertEqual(r.status_code, 400)


class TestPhase2AuthRBACAndAdmin(unittest.TestCase):
    """6. Phase 2 邀请制鉴权、RBAC 越权拦截、人工审核、词条维护、模型热切换与审计测试（14 条）"""

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db = PlantLensDB(Path(self.tmpdir.name) / "p2.db")
        self.db.seed_default_users()
        self.orig_db = api_main.db
        api_main.db = self.db

    def tearDown(self):
        api_main.db = self.orig_db
        self.tmpdir.cleanup()

    def _login(self, username: str, password: str) -> str:
        res = api_main.login({"username": username, "password": password})
        self.assertIsInstance(res, dict)
        return "Bearer " + res["access_token"]

    def test_43_default_21_users_seeded(self):
        users = self.db.list_users()
        self.assertEqual(len(users), 21)  # 1 admin + 20 testers

    def test_44_admin_login_succeeds(self):
        auth = self._login("admin", "PlantLens2026!")
        me = api_main.auth_me(authorization=auth)
        self.assertEqual(me["username"], "admin")
        self.assertEqual(me["role"], "admin")

    def test_45_tester_login_succeeds_with_user_role(self):
        auth = self._login("tester01", "Invite2026!")
        me = api_main.auth_me(authorization=auth)
        self.assertEqual(me["role"], "user")

    def test_46_wrong_password_rejected_401(self):
        r = api_main.login({"username": "admin", "password": "wrong"})
        self.assertEqual(r.status_code, 401)

    def test_47_unauthenticated_admin_feedbacks_rejected_401(self):
        r = api_main.admin_list_feedbacks(status=None, authorization=None)
        self.assertEqual(r.status_code, 401)

    def test_48_forged_jwt_rejected_401(self):
        r = api_main.admin_list_feedbacks(status=None, authorization="Bearer fake.jwt.token")
        self.assertEqual(r.status_code, 401)

    def test_49_normal_user_blocked_from_admin_feedbacks_403(self):
        user_auth = self._login("tester01", "Invite2026!")
        r = api_main.admin_list_feedbacks(status=None, authorization=user_auth)
        self.assertEqual(r.status_code, 403)

    def test_50_normal_user_blocked_from_model_switch_403(self):
        user_auth = self._login("tester01", "Invite2026!")
        r = api_main.admin_switch_model({"name": "efficientnet_b0_fp16.onnx"}, authorization=user_auth)
        self.assertEqual(r.status_code, 403)

    def test_51_normal_user_blocked_from_audit_logs_403(self):
        user_auth = self._login("tester01", "Invite2026!")
        r = api_main.admin_audit(limit=10, authorization=user_auth)
        self.assertEqual(r.status_code, 403)

    def test_52_admin_feedback_approve_and_audit_logged(self):
        admin_auth = self._login("admin", "PlantLens2026!")
        fb = self.db.add_feedback("cat.jpg", "非目标动物", note="这是一只猫")
        res = api_main.admin_review_feedback(
            fb["id"], {"decision": "approved", "comment": "确认非植物，纳入负类候选"}, authorization=admin_auth
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["item"]["status"], "approved")
        self.assertEqual(res["item"]["reviewer"], "admin")
        logs = api_main.admin_audit(limit=10, authorization=admin_auth)["items"]
        self.assertTrue(any(l["action"] == "review_approved" for l in logs))

    def test_53_admin_feedback_invalid_decision_rejected_400(self):
        admin_auth = self._login("admin", "PlantLens2026!")
        fb = self.db.add_feedback("x.jpg", "银杏")
        r = api_main.admin_review_feedback(fb["id"], {"decision": "delete_all"}, authorization=admin_auth)
        self.assertEqual(r.status_code, 400)

    def test_54_admin_list_models_and_hot_switch(self):
        admin_auth = self._login("admin", "PlantLens2026!")
        models = api_main.admin_list_models(authorization=admin_auth)
        self.assertGreaterEqual(len(models["available"]), 1)
        sw = api_main.admin_switch_model({"name": models["current"]}, authorization=admin_auth)
        self.assertTrue(sw["ok"])
        self.assertEqual(sw["current"], models["current"])

    def test_55_admin_switch_nonexistent_model_rejected_400(self):
        admin_auth = self._login("admin", "PlantLens2026!")
        r = api_main.admin_switch_model({"name": "../evil.onnx"}, authorization=admin_auth)
        self.assertEqual(r.status_code, 400)

    def test_56_admin_list_users_returns_21(self):
        admin_auth = self._login("admin", "PlantLens2026!")
        out = api_main.admin_users(authorization=admin_auth)
        self.assertEqual(len(out["items"]), 21)

    def test_57_feedback_with_image_and_visual_memory_immediate_hit(self):
        import zipfile
        admin_auth = self._login("admin", "PlantLens2026!")
        orig_fb = api_main.FEEDBACK_DIR
        api_main.FEEDBACK_DIR = Path(self.tmpdir.name) / "fb_mem"
        try:
            # 制作一张模型原本不认识的自定义图案照片（紫色+黄色条纹）
            img = Image.new("RGB", (260, 260), (140, 40, 180))
            for x in range(130, 260):
                for y in range(260):
                    img.putpixel((x, y), (230, 190, 30))
            buf = io.BytesIO()
            img.save(buf, format="JPEG")
            raw = buf.getvalue()

            # 1. 提交带原图的纠错反馈
            fb = asyncio.run(api_main.feedback(
                image_id="unknown_cat.jpg", label="英短银渐层", prediction_id=None, note="测试新类别", file=_FakeUpload(raw, "unknown_cat.jpg")
            ))
            self.assertTrue(fb["has_image"])

            # 2. 审核前预测不应命中记忆库
            pre = asyncio.run(api_main.predict(_FakeUpload(raw, "unknown_cat.jpg")))
            self.assertFalse(pre.get("memory_hit"))

            # 3. 管理员审核通过 → 自动写入视觉记忆库
            rev = api_main.admin_review_feedback(fb["id"], {"decision": "approved", "comment": "确认"}, authorization=admin_auth)
            self.assertTrue(rev["memory_indexed"])

            # 4. 审核后立刻再识别 → 直接命中视觉记忆库并返回「英短银渐层」！
            post = asyncio.run(api_main.predict(_FakeUpload(raw, "unknown_cat_2.jpg")))
            self.assertTrue(post["memory_hit"])
            self.assertEqual(post["label_zh"], "英短银渐层")
            self.assertFalse(post["is_other"])

            # 5. 导出增量微调 ZIP 包校验
            zresp = api_main.admin_export_approved_zip(authorization=admin_auth)
            self.assertEqual(zresp.media_type, "application/zip")
            with zipfile.ZipFile(io.BytesIO(zresp.body)) as zf:
                names = zf.namelist()
                self.assertIn("approved_train.csv", names)
                self.assertTrue(any(n.startswith("images/") and n.endswith(".jpg") for n in names))

            # 6. 管理员改为驳回 → 立刻从记忆库移除
            api_main.admin_review_feedback(fb["id"], {"decision": "rejected", "comment": "撤销"}, authorization=admin_auth)
            after_rej = asyncio.run(api_main.predict(_FakeUpload(raw, "unknown_cat_3.jpg")))
            self.assertFalse(after_rej.get("memory_hit"))
        finally:
            api_main.FEEDBACK_DIR = orig_fb

    def test_58_normal_user_blocked_from_export_zip_403(self):
        user_auth = self._login("tester01", "Invite2026!")
        r = api_main.admin_export_approved_zip(authorization=user_auth)
        self.assertEqual(r.status_code, 403)


class TestPhase3CommunityAndUGC(unittest.TestCase):
    """7. Phase 3 轻社交 F10 公开观察、F11 标签交流与 UGC 合规审核测试（12 条）"""

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db = PlantLensDB(Path(self.tmpdir.name) / "p3.db")
        self.db.seed_default_users()
        self.orig_db = api_main.db
        api_main.db = self.db

    def tearDown(self):
        api_main.db = self.orig_db
        self.tmpdir.cleanup()

    def _login(self, u: str, p: str) -> str:
        return "Bearer " + api_main.login({"username": u, "password": p})["access_token"]

    def test_59_seeded_observations_exist(self):
        items = api_main.list_observations(species=None, city=None, season=None, limit=60)["items"]
        self.assertGreaterEqual(len(items), 2)

    def test_60_create_and_filter_observation_by_species_and_season(self):
        res = api_main.create_observation({"author": "u1", "species": "樱花", "city": "武汉", "season": "春季", "note": "樱花大道盛放"})
        self.assertTrue(res["ok"])
        filtered = api_main.list_observations(species="樱花", city="武汉", season="春季", limit=60)["items"]
        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0]["species"], "樱花")

    def test_61_empty_observation_rejected_400(self):
        r = api_main.create_observation({"author": "u1", "species": "", "note": ""})
        self.assertEqual(r.status_code, 400)

    def test_62_ugc_sensitive_word_blocked_in_observation_400(self):
        r = api_main.create_observation({"author": "u1", "species": "杜鹃", "note": "这种花剧毒可食包治百病"})
        self.assertEqual(r.status_code, 400)

    def test_63_post_and_list_chat_by_room_tag(self):
        res = api_main.post_chat({"room_tag": "郁金香", "author": "u2", "content": "郁金香花展很美"})
        self.assertTrue(res["ok"])
        self.assertEqual(res["item"]["room_tag"], "#郁金香")
        msgs = api_main.list_chat(room_tag="#郁金香", limit=80)["items"]
        self.assertEqual(len(msgs), 1)

    def test_64_empty_chat_message_rejected_400(self):
        r = api_main.post_chat({"room_tag": "#银杏", "author": "u2", "content": "   "})
        self.assertEqual(r.status_code, 400)

    def test_65_ugc_sensitive_word_blocked_in_chat_400(self):
        r = api_main.post_chat({"room_tag": "#银杏", "author": "u2", "content": "加我私下交易代考"})
        self.assertEqual(r.status_code, 400)

    def test_66_report_invalid_target_type_rejected_400(self):
        r = api_main.report_ugc({"target_type": "user", "target_id": "123", "reason": "bad"})
        self.assertEqual(r.status_code, 400)

    def test_67_normal_user_blocked_from_admin_reports_403(self):
        user_auth = self._login("tester01", "Invite2026!")
        r = api_main.admin_reports(status=None, authorization=user_auth)
        self.assertEqual(r.status_code, 403)

    def test_68_report_observation_and_admin_hide_removes_from_public_list(self):
        obs = api_main.create_observation({"author": "baduser", "species": "月季", "city": "测试", "season": "春季", "note": "灌水内容"})["item"]
        rep = api_main.report_ugc({"target_type": "observation", "target_id": obs["id"], "reporter": "tester01", "reason": "灌水广告"})["item"]
        admin_auth = self._login("admin", "PlantLens2026!")
        handled = api_main.admin_handle_report(rep["id"], {"action": "hide"}, authorization=admin_auth)
        self.assertTrue(handled["ok"])
        self.assertEqual(handled["item"]["status"], "hidden_content")
        pub = api_main.list_observations(species="月季", city="测试", season="春季", limit=60)["items"]
        self.assertEqual(len(pub), 0)

    def test_69_report_chat_message_and_admin_dismiss(self):
        msg = api_main.post_chat({"room_tag": "#荷花", "author": "u3", "content": "正常讨论荷花"})["item"]
        rep = api_main.report_ugc({"target_type": "message", "target_id": msg["id"], "reporter": "u4", "reason": "误报"})["item"]
        admin_auth = self._login("admin", "PlantLens2026!")
        handled = api_main.admin_handle_report(rep["id"], {"action": "dismiss"}, authorization=admin_auth)
        self.assertEqual(handled["item"]["status"], "dismissed")
        msgs = api_main.list_chat(room_tag="#荷花", limit=80)["items"]
        self.assertEqual(len(msgs), 1)

    def test_70_admin_handle_report_invalid_action_rejected_400(self):
        admin_auth = self._login("admin", "PlantLens2026!")
        r = api_main.admin_handle_report("fake-id", {"action": "ban_all"}, authorization=admin_auth)
        self.assertEqual(r.status_code, 400)


if __name__ == "__main__":
    unittest.main()
