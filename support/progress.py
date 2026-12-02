"""
progress.py — 纯标准库进度条

不引入 tqdm 等第三方依赖，使用 \r 覆盖当前行实现。
所有长运行模块（OSM、DHI、GRC）统一使用。

用法:
    from support.progress import ProgressBar
    p = ProgressBar(100, desc="Processing")
    for i in range(100):
        do_work()
        p.update(1)
    p.close()
"""

import sys
import time
import threading

_stderr_lock = threading.Lock()


class ProgressBar:
    """终端进度条，\r 覆盖当前行。

    显示格式:
      desc [████████░░░░░░░░░░] 45/100 (45%) | 2.3it/s | ETA 0:30
    """

    def __init__(self, total: int, desc: str = "", width: int = 25,
                 min_interval: float = 0.3):
        """
        Args:
            total: 总步数
            desc: 前置描述文字
            width: 进度条宽度（字符数）
            min_interval: 最小刷新间隔（秒），避免刷屏
        """
        self.total = max(total, 1)
        self.desc = desc
        self.width = width
        self.min_interval = min_interval

        self.n = 0
        self.start_time = time.time()
        self.last_draw = 0.0

    def update(self, n: int = 1, info: str = ""):
        """增量更新进度。

        Args:
            n: 增加的步数
            info: 额外信息（显示在进度条后）
        """
        self.n = min(self.n + n, self.total)
        now = time.time()

        # 节流：仅在最后一步或超过 min_interval 时刷新
        if self.n < self.total and now - self.last_draw < self.min_interval:
            return

        self.last_draw = now
        self._draw(info)

    def _draw(self, info: str = ""):
        """绘制进度条。"""
        pct = self.n / self.total
        filled = int(self.width * pct)
        bar = "█" * filled + "░" * (self.width - filled)

        elapsed = time.time() - self.start_time
        if self.n > 0 and elapsed > 0:
            rate = self.n / elapsed
            remain = (self.total - self.n) / rate if rate > 0 else 0
            eta_str = f"{int(remain // 60)}:{int(remain % 60):02d}"
            rate_str = f"{rate:.1f}it/s" if rate >= 1 else f"{1/rate:.1f}s/it"
        else:
            eta_str = "?"
            rate_str = "?"

        line = (
            f"\r{self.desc} [{bar}] {self.n}/{self.total} ({pct:.0%})"
            f" | {rate_str} | ETA {eta_str}"
        )
        if info:
            line += f" | {info}"

        # 清除行尾残留（加锁防多线程交错）
        with _stderr_lock:
            sys.stderr.write(line + "\033[K")
            sys.stderr.flush()

    def close(self, ok: bool = True):
        """完成并打印最终状态。

        Args:
            ok: True → ✅, False → ❌
        """
        icon = "✅" if ok else "❌"
        elapsed = time.time() - self.start_time
        elapsed_str = f"{int(elapsed // 60)}m{int(elapsed % 60)}s"
        sys.stderr.write(
            f"\r{icon} {self.desc} — {self.n}/{self.total} done "
            f"in {elapsed_str}\033[K\n"
        )
        sys.stderr.flush()
