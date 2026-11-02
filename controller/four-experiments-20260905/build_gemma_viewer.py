"""Build a private, offline paired viewer from verified local evaluation outputs."""
import json
from pathlib import Path
from analyze_gemma_heldout import load, SETTINGS

HERE = Path(__file__).resolve().parent

def payload():
    base, sft = load('base'), load('sft')
    for key in SETTINGS:
        assert base[0][key] == sft[0][key], key
    assert base[3].keys() == sft[3].keys()
    rows = []
    for key, b in base[3].items():
        s = sft[3][key]
        assert all(b[f] == s[f] for f in ('dataset', 'problem', 'gold_answer'))
        row = {f:b[f] for f in ('id', 'dataset', 'problem', 'gold_answer')}
        for name, scored, generated in [('base', b, base[2][key]), ('sft', s, sft[2][key])]:
            row[name] = {f:scored.get(f) for f in ('response','generated_token_count','answer_correct','parse_success','extracted_answer','parse_method')}
            row[name]['finish_reason'] = generated.get('finish_reason', scored.get('finish_reason', 'unknown'))
        rows.append(row)
    return rows

def main():
    rows = payload()
    # Prevent generated responses from closing the inert JSON script element.
    data = json.dumps(rows, ensure_ascii=True).replace('<', '\\u003c').replace('>', '\\u003e').replace('&', '\\u0026')
    template = (HERE/'gemma_viewer_template.html').read_text()
    assert template.count('PAYLOAD_JSON') == 1
    output = HERE/'gemma-rollout-viewer.html'
    output.write_text(template.replace('PAYLOAD_JSON', data))
    print(f'{output}: {len(rows)} verified pairs, {output.stat().st_size:,} bytes')

if __name__ == '__main__':
    main()
