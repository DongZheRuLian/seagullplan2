# Honor State Reader

This tool converts one Honor of Kings screenshot into a structured state JSON
for the central tactical model.

It follows the project boundary:

- perception tools read UI, cooldowns, HP bars, targets, and distances;
- maintained knowledge files provide hero / item / skill facts;
- the 7B/13B/31B central model only performs tactical reasoning.

## Basic Usage

```bash
python3 -m honor_state_reader.read_honor_state \
  --image_path /path/to/screenshot.png \
  --output_dir outputs/honor_state_demo \
  --allow_ocr_fail \
  --save_debug_rois
```

Output:

```text
outputs/honor_state_demo/honor_state.json
outputs/honor_state_demo/debug_rois/
```

## With Detector Output

If GroundingDINO / DINOv2 already produced a `result.json`, pass it in:

```bash
python3 -m honor_state_reader.read_honor_state \
  --image_path /path/to/screenshot.png \
  --detections_json outputs/honor_detect/result.json
```

The reader will classify each box as ally/enemy/unknown by sampling the HP bar
color above the detected box, then bucket screen distance as `near/mid/far`.

## With Hero Visual RAG

For the current Honor pipeline, DINOv2 is used after detection: crop each
detected character box, retrieve the closest hero samples from a local gallery,
then use the HP-bar color to decide ally/enemy.

Build a hero gallery index from local screenshots:

```bash
python3 build_honor_hero_visual_index.py \
  --gallery_dir data/honor/hero_gallery \
  --output_dir rag_index_honor_heroes \
  --cpu-only
```

Expected gallery layout:

```text
data/honor/hero_gallery/
  干将莫邪/
    001.png
    002.png
  孙尚香/
    001.png
```

Run the state reader with detector output and the hero index:

```bash
python3 -m honor_state_reader.read_honor_state \
  --image_path /path/to/screenshot.png \
  --detections_json outputs/honor_detect/result.json \
  --hero_index_path rag_index_honor_heroes/hero_visual.index \
  --hero_metadata_path rag_index_honor_heroes/hero_metadata.json \
  --match_context_json data/honor/match_context.json \
  --cpu_only
```

If a detected box is classified as `enemy`, retrieval is first restricted to
`enemy_heroes` from `match_context.json`; if it is `ally`, retrieval is first
restricted to `self_hero + ally_heroes`. If scoped retrieval has no result, the
reader falls back to the global gallery and marks `candidate_scope` as
`global_fallback`.

Hero identity confidence is independent from side confidence:

```json
{
  "side": "enemy",
  "side_source": "hp_bar_color",
  "side_confidence": "medium",
  "hero_recognition": {
    "name": "孙尚香",
    "confidence": "medium",
    "source": "dinov2_visual_rag",
    "candidate_scope": "enemy",
    "topk": []
  }
}
```

## With Match and Knowledge Context

```bash
python3 -m honor_state_reader.read_honor_state \
  --image_path /path/to/screenshot.png \
  --match_context_json data/honor/match_context.json \
  --hero_kb_json data/honor/hero_kb.json \
  --item_kb_json data/honor/item_kb.json \
  --self_skill_json data/honor/self_hero_skills.json
```

Suggested `match_context.json`:

```json
{
  "self_hero": "干将莫邪",
  "self_role": "mage",
  "ally_heroes": ["..."],
  "enemy_heroes": ["..."]
}
```

Suggested `self_hero_skills.json`:

```json
{
  "skills": {
    "skill_1": {
      "name": "护主邪冢",
      "skill_type": ["control", "self_peel"],
      "usage": "敌方刺客突脸时优先保留，不要随便交。"
    },
    "skill_2": {
      "name": "雌雄双剑·近",
      "skill_type": ["poke", "damage"],
      "usage": "安全距离消耗或配合大招爆发。"
    },
    "ultimate": {
      "name": "剑来",
      "skill_type": ["ultimate", "burst"],
      "usage": "目标残血或队友控制命中后再接，提高命中率。"
    }
  }
}
```

## Build Central-Model Prompt

```bash
python3 -m honor_state_reader.build_tactical_prompt \
  --state_json outputs/honor_state_demo/honor_state.json \
  --task can_push_tower \
  --question "这波能不能继续推塔？"
```

The prompt asks the model to output structured reasoning:

```json
{
  "key_observations": [],
  "risk_analysis": [],
  "decision": "...",
  "action_plan": [],
  "companion_response": "..."
}
```

## Notes

- `data/honor/honor_ui_config.json` is calibrated from a 1280x589 screenshot.
  The reader rescales ROIs automatically for other resolutions.
- Minimap exact hero identity is left as a future tracker. For now, use the
  maintained match context and detector / HP-bar observations for tactical
  judgement.
- OCR failures are not fatal when `--allow_ocr_fail` is set. Unknown fields are
  kept as `null` or `unknown` so the central model learns not to hallucinate.
