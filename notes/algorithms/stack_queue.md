# 栈 & 队列

> 2026-12-11 先过了一遍队列的性质（做 198 时自己用了「三格队列滚动」）；系统学习在路线图第 4 站。

## 卡 1：队列（queue）—— 先进先出

- **先进先出（FIFO）**：从队尾进，从队头出，像排队买票
- 基本操作都是 O(1)：入队（队尾加一个）、出队（队头拿走一个）、看队头
- Python 用 `collections.deque`（双端队列）：

```python
from collections import deque

q = deque()
q.append(1)        # 入队：从右边（队尾）进
q.append(2)
q.popleft()        # 出队：从左边（队头）出 → 1
q[0]               # 看队头 → 2
```

- **别用 list 当队列**：`list.pop(0)` 要把后面所有元素往前挪一格，是 O(n)
- `deque` 两头都能进出：`appendleft` / `pop` 也是 O(1)

## 卡 2：定长队列 —— 自动挤掉最旧的

- `deque(maxlen=k)`：满了以后再 `append`，最旧的那个自动从另一头挤出去
- 正好是 198 打家劫舍「三格队列滚动」的写法：

```python
q = deque(maxlen=3)
for x in [2, 7, 9, 3]:
    q.append(x)
# q == deque([7, 9, 3])，2 被挤掉了
```

## 卡 3：和栈对比

| | 栈（stack） | 队列（queue） |
|---|---|---|
| 顺序 | 后进先出（LIFO），像一摞盘子 | 先进先出（FIFO），像排队 |
| Python | `list`：`append` / `pop` | `deque`：`append` / `popleft` |
| 典型用途 | 括号匹配、撤销、深度优先搜索 | 广度优先搜索（BFS）、滑动窗口、任务调度 |
