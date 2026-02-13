# LLM MCTS CLI

本项目提供一个本地可部署的 Python CLI，用于：

1. 解析 `idea.json` 为 `baseline.json`、`problem.txt`、`actions_{uid}.json`
2. 生成 `ideas_repro.json` 并计算相似度
3. 低于阈值时迭代优化动作
4. 构建动作空间并通过 MCTS 搜索最佳动作序列
5. 输出 `best_actions.json` 与最终改进后的 `ideas_repro.json`

## 安装

```bash
pip install -r requirements.txt
```

## 运行

```bash
python llm_mcts_cli.py \
  --idea path/to/idea.json \
  --model gpt-4o-mini \
  --api-key $OPENAI_API_KEY \
  --base-url https://api.openai.com/v1
```

如果使用 Ollama：

```bash
python llm_mcts_cli.py \
  --idea path/to/idea.json \
  --model ollama#qwen2.5:7b \
  --base-url http://localhost:11434
```

输出会写入 `runs/<uid>/`。
