#!/usr/bin/env python3
import argparse
import json
import math
import os
import random
import re
import uuid
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
import openai
import tiktoken
from ollama import Client as OllClient

openai_client = None
ollama_client = None


def calculate_cost(model: str, tokens_in: int, tokens_out: int) -> float:
    # Simple placeholder pricing map (USD / 1M tokens)
    pricing = {
        "gpt-4o": (5.0, 15.0),
        "gpt-4o-mini": (0.15, 0.6),
        "o1": (15.0, 60.0),
        "o1-mini": (3.0, 12.0),
        "default": (1.0, 2.0),
    }
    in_price, out_price = pricing.get(model, pricing["default"])
    return (tokens_in * in_price + tokens_out * out_price) / 1_000_000


def save_token_result(uid: str, model: str, tokens_in: int, tokens_out: int, messages: List[Dict[str, str]], answer: str) -> str:
    path = Path("token_usage") / f"{uid}_{model.replace('/', '_')}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "uid": uid,
        "model": model,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "messages": messages,
        "answer_preview": answer[:200],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(path)


def get_chat_response(api_key, base_url, model, messages, stream=False, temperature=0.7, num_ctx=24000, num_predict=4096):
    global openai_client, ollama_client  # 声明使用全局变量

    system_prompt = messages[0]["content"] if messages and messages[0]["role"] == "system" else ""
    prompt = "".join([m["content"] for m in messages if m["role"] == "user"])

    if "ollama" in model:
        parts = re.split('#', model)

        print("parts[1]={}".format(parts[1]))

        if ollama_client is None:
            ollama_client = OllClient(host=base_url, headers={'x-some-header': 'some-value'})
        response = ollama_client.chat(model=parts[1], messages=messages, options={"temperature": temperature, "num_ctx": num_ctx, "num_predict": num_predict})

        if response:
            # 返回回复内容
            answer = response['message']['content'] if isinstance(response, dict) else response.message.content
        else:
            return None

    else:
        print("Using openai interface api")
        # 创建 OpenAI 客户端
        if openai_client is None:
            openai_client = openai.OpenAI(api_key=api_key, base_url=base_url)
        print("api_key:{} base_url:{}".format(api_key, base_url))
        response = None
        try:
            # 调用模型生成聊天回复
            response = openai_client.chat.completions.create(
                model=model,
                messages=messages,
                stream=stream,
                temperature=temperature
            )
        except httpx.HTTPStatusError as e:
            print("API 请求失败:", e.response.status_code, e.response.text)
            return {"error": "服务器错误，请稍后重试"}
        except Exception as e:
            print(f"Failed to generate chat response. Error type: {type(e).__name__}")
            print(f"Error details: {str(e)}")
            # For more detailed HTTP errors (if using requests underneath)
            if hasattr(e, 'response'):
                print(f"HTTP Status: {e.response.status_code}")
                print(f"Response body: {e.response.text}")

        if response:
            # 返回回复内容
            answer = response.choices[0].message.content
        else:
            return None

    # ✅ 计算 token
    try:
        if model in ["o1-preview", "o1-mini", "claude-3.5-sonnet", "o1"]:
            encoding = tiktoken.encoding_for_model("gpt-4o")
        elif model == "deepseek-chat":
            encoding = tiktoken.get_encoding("cl100k_base")
        else:
            encoding = tiktoken.encoding_for_model(model)
    except Exception:
        print("Fallback to default tokenizer")
        encoding = tiktoken.get_encoding("cl100k_base")

    tokens_in = len(encoding.encode(system_prompt + prompt))
    tokens_out = len(encoding.encode(answer))
    _ = calculate_cost(model, tokens_in, tokens_out)

    _ = save_token_result("default", model, tokens_in, tokens_out, messages, answer)
    return answer


def cosine_similarity(text1: str, text2: str) -> float:
    try:
        from sentence_transformers import SentenceTransformer
        from sklearn.metrics.pairwise import cosine_similarity as sk_cosine_similarity

        model = SentenceTransformer("all-MiniLM-L6-v2")
        emb = model.encode([text1, text2])
        return float(sk_cosine_similarity([emb[0]], [emb[1]])[0][0])
    except Exception:
        # fallback when model download is unavailable
        tokens1 = set(re.findall(r"\w+", text1.lower()))
        tokens2 = set(re.findall(r"\w+", text2.lower()))
        if not tokens1 or not tokens2:
            return 0.0
        return len(tokens1 & tokens2) / math.sqrt(len(tokens1) * len(tokens2))


@dataclass
class MCTSNode:
    state_actions: List[str]
    parent: Optional["MCTSNode"] = None
    children: Dict[str, "MCTSNode"] = field(default_factory=dict)
    untried_actions: List[str] = field(default_factory=list)
    visits: int = 0
    value: float = 0.0

    def ucb1(self, c: float) -> float:
        if self.visits == 0:
            return float("inf")
        parent_visits = self.parent.visits if self.parent else 1
        return self.value + c * math.sqrt(math.log(parent_visits + 1) / self.visits)


class IdeaRefinementPipeline:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.root_dir = Path(args.output_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def _ask_llm(self, system: str, user: str, temperature: float = 0.2) -> str:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        answer = get_chat_response(
            api_key=self.args.api_key,
            base_url=self.args.base_url,
            model=self.args.model,
            messages=messages,
            temperature=temperature,
        )
        if isinstance(answer, dict) and "error" in answer:
            raise RuntimeError(answer["error"])
        return answer

    def _extract_json(self, text: str) -> Dict[str, Any]:
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", text, flags=re.S)
            if match:
                return json.loads(match.group(0))
            raise

    def parse_idea(self, uid_dir: Path, idea: Dict[str, Any]) -> Tuple[Dict[str, Any], str, List[Dict[str, Any]]]:
        prompt = (
            "基于摘要生成 JSON: {\"baseline\":...,\"problem\":...,\"actions\":[{\"action_id\":...,\"description\":...}]}.\n"
            f"摘要: {json.dumps(idea, ensure_ascii=False)}"
        )
        raw = self._ask_llm("你是科研想法结构化助手，必须输出合法 JSON。", prompt)
        structured = self._extract_json(raw)
        baseline = {"baseline": structured.get("baseline", "")}
        problem = structured.get("problem", "")
        actions = structured.get("actions", [])

        (uid_dir / "baseline.json").write_text(json.dumps(baseline, ensure_ascii=False, indent=2), encoding="utf-8")
        (uid_dir / "problem.txt").write_text(problem, encoding="utf-8")
        (uid_dir / f"actions_{uid_dir.name}.json").write_text(json.dumps(actions, ensure_ascii=False, indent=2), encoding="utf-8")
        return baseline, problem, actions

    def generate_repro_idea(self, baseline: Dict[str, Any], actions: List[Dict[str, Any]]) -> Dict[str, Any]:
        user = (
            f"基线: {json.dumps(baseline, ensure_ascii=False)}\n"
            f"动作: {json.dumps(actions, ensure_ascii=False)}\n"
            "请生成重现版科研摘要 JSON，字段: title, summary, key_points(list)。"
        )
        raw = self._ask_llm("你是科研写作助手，输出合法 JSON。", user)
        return self._extract_json(raw)

    def refine_actions(self, idea: Dict[str, Any], baseline: Dict[str, Any], actions: List[Dict[str, Any]], score: float) -> List[Dict[str, Any]]:
        user = (
            "当前动作不足导致相似度偏低，请补充关键步骤并返回 actions JSON array。\n"
            f"原摘要: {json.dumps(idea, ensure_ascii=False)}\n"
            f"基线: {json.dumps(baseline, ensure_ascii=False)}\n"
            f"已有动作: {json.dumps(actions, ensure_ascii=False)}\n"
            f"当前相似度: {score}"
        )
        raw = self._ask_llm("你是动作优化助手，只输出 JSON 数组。", user)
        parsed = json.loads(raw) if raw.strip().startswith("[") else self._extract_json(raw).get("actions", actions)
        return parsed

    def run_mcts(self, idea_text: str, baseline: Dict[str, Any], problem: str, action_space: List[str], uid_dir: Path) -> List[str]:
        root = MCTSNode(state_actions=[], untried_actions=action_space[:])
        c = self.args.exploration
        best_actions = []
        best_reward = float("-inf")
        logs = []

        for _ in range(self.args.mcts_iterations):
            node = root
            while not node.untried_actions and node.children:
                node = max(node.children.values(), key=lambda ch: ch.ucb1(c))

            if node.untried_actions:
                action = random.choice(node.untried_actions)
                node.untried_actions.remove(action)
                new_state = node.state_actions + [action]
                child = MCTSNode(
                    state_actions=new_state,
                    parent=node,
                    untried_actions=[a for a in action_space if a not in new_state],
                )
                node.children[action] = child
                node = child

            sim_actions = node.state_actions[:]
            while len(sim_actions) < self.args.rollout_steps:
                candidates = [a for a in action_space if a not in sim_actions]
                if not candidates:
                    break
                sim_actions.append(random.choice(candidates))

            repro = self.generate_repro_idea(baseline, [{"action_id": i + 1, "description": a} for i, a in enumerate(sim_actions)])
            reward = cosine_similarity(idea_text, json.dumps(repro, ensure_ascii=False))

            if reward > best_reward:
                best_reward = reward
                best_actions = sim_actions[:]

            cur = node
            while cur:
                cur.visits += 1
                cur.value = ((cur.value * (cur.visits - 1)) + reward) / cur.visits
                cur = cur.parent

            logs.append({"state": node.state_actions, "reward": reward})

        (uid_dir / "mcts_log.txt").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in logs), encoding="utf-8")
        return best_actions

    def process_uid(self, idea_path: Path, uid: str) -> None:
        uid_dir = self.root_dir / uid
        uid_dir.mkdir(parents=True, exist_ok=True)

        idea = json.loads(idea_path.read_text(encoding="utf-8"))
        idea_text = json.dumps(idea, ensure_ascii=False)

        baseline, problem, actions = self.parse_idea(uid_dir, idea)

        best_repro = {}
        for i in range(self.args.max_iter):
            repro = self.generate_repro_idea(baseline, actions)
            score = cosine_similarity(idea_text, json.dumps(repro, ensure_ascii=False))
            (uid_dir / "ideas_repro.json").write_text(json.dumps(repro, ensure_ascii=False, indent=2), encoding="utf-8")
            (uid_dir / "similarity_score.txt").write_text(f"threshold={self.args.threshold}\nscore={score}\n", encoding="utf-8")
            with (uid_dir / "log.txt").open("a", encoding="utf-8") as f:
                f.write(f"iter={i + 1}, score={score}, actions={json.dumps(actions, ensure_ascii=False)}\n")
            best_repro = repro
            if score >= self.args.threshold:
                break
            actions = self.refine_actions(idea, baseline, actions, score)
            (uid_dir / f"actions_{uid}.json").write_text(json.dumps(actions, ensure_ascii=False, indent=2), encoding="utf-8")

        action_texts = [a["description"] if isinstance(a, dict) else str(a) for a in actions]
        counts = Counter(action_texts)
        total = sum(counts.values()) or 1
        probs = {k: v / total for k, v in counts.items()}
        (uid_dir / "action_probabilities.json").write_text(json.dumps(probs, ensure_ascii=False, indent=2), encoding="utf-8")

        best_actions = self.run_mcts(idea_text, baseline, problem, action_texts, uid_dir)
        final = self.generate_repro_idea(baseline, [{"action_id": i + 1, "description": a} for i, a in enumerate(best_actions)])
        (uid_dir / "ideas_repro.json").write_text(json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8")
        (uid_dir / "best_actions.json").write_text(json.dumps(best_actions, ensure_ascii=False, indent=2), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LLM+MCTS 科研想法重现与改进 CLI")
    parser.add_argument("--idea", required=True, help="idea.json 路径")
    parser.add_argument("--uid", default=None, help="实验 uid（默认自动生成）")
    parser.add_argument("--output-dir", default="runs", help="输出目录")
    parser.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY", ""))
    parser.add_argument("--base-url", default=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--model", default="gpt-4o-mini", help="模型名，Ollama 请用 ollama#model_name")
    parser.add_argument("--threshold", type=float, default=0.85)
    parser.add_argument("--max-iter", type=int, default=5)
    parser.add_argument("--mcts-iterations", type=int, default=50)
    parser.add_argument("--rollout-steps", type=int, default=3)
    parser.add_argument("--exploration", type=float, default=1.4)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    uid = args.uid or str(uuid.uuid4())[:8]
    pipeline = IdeaRefinementPipeline(args)
    pipeline.process_uid(Path(args.idea), uid)
    print(f"Done. Results in: {Path(args.output_dir) / uid}")


if __name__ == "__main__":
    main()
