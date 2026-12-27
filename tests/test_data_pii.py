"""数据安全守卫：processed 与 outputs 中不得出现手机号/邮箱/身份证/QQ 号。

HC3 为公开问答语料，若扫描发现疑似 PII，应在语料构建阶段增加脱敏后再发布。
"""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCAN_DIRS = [ROOT / "data" / "processed", ROOT / "outputs" / "tables"]
SUFFIXES = {".jsonl", ".csv", ".json", ".txt"}

PATTERNS = {
    "phone_cn": re.compile(r"(?<![\d.])1[3-9]\d{9}(?![\d.])"),
    "email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    # 身份证：6 位地址码 + 19/20 开头的出生日期 + 月日 + 3 位顺序码 + 校验位；
    # 显式排除小数点相邻，避免把 0.034482758620689655 这类长小数误判为身份证。
    "id_cn": re.compile(
        r"(?<![\d.A-Za-z])[1-9]\d{5}(?:19|20)\d{2}"
        r"(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx](?![\dA-Za-z.])"
    ),
    "qq": re.compile(r"(?:QQ|qq|Q\s*Q)[:：\s]*?(\d{5,11})"),
    # DeepSeek/OpenAI 风格密钥（sk- 后至少 20 位），防止 Key 随结果文件提交
    "api_key": re.compile(r"sk-[A-Za-z0-9\-_]{20,}"),
}

# 公开数据中可能出现的示例号码白名单（如 13800138000 测试号段）
WHITELIST = {"13800138000", "13000000000", "13900000000"}


class TestNoPII(unittest.TestCase):
    def test_no_pii_in_published_data(self):
        findings = []
        for d in SCAN_DIRS:
            if not d.exists():
                continue
            for p in d.rglob("*"):
                if p.suffix.lower() not in SUFFIXES or not p.is_file():
                    continue
                text = p.read_text(encoding="utf-8", errors="ignore")
                for kind, pat in PATTERNS.items():
                    for m in pat.finditer(text):
                        val = m.group(0)
                        if any(w in val for w in WHITELIST):
                            continue
                        findings.append(f"{p.relative_to(ROOT)} [{kind}] {val[:40]}")
        self.assertEqual(findings, [], msg="发现疑似 PII：\n" + "\n".join(findings[:30]))


if __name__ == "__main__":
    unittest.main()
