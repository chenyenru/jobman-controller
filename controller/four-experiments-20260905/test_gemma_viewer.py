import json
from html.parser import HTMLParser
from pathlib import Path

class Scripts(HTMLParser):
    def __init__(self):
        super().__init__()
        self.current = None
        self.blocks = []
    def handle_starttag(self, tag, attrs):
        if tag == 'script':
            self.current = [dict(attrs), '']
            self.blocks.append(self.current)
    def handle_data(self, data):
        if self.current is not None:
            self.current[1] += data
    def handle_endtag(self, tag):
        if tag == 'script':
            self.current = None

def test_built_viewer_keeps_all_pairs_and_inert_raw_text():
    page = Path(__file__).with_name('gemma-rollout-viewer.html').read_text()
    parser = Scripts()
    parser.feed(page)
    assert len(parser.blocks) == 2  # No model output can inject another script.
    attrs, data = parser.blocks[0]
    assert attrs == {'type':'application/json', 'id':'data'}
    rows = json.loads(data)
    assert len(rows) == len({r['id'] for r in rows}) == 445
    assert sum(r['base']['answer_correct'] for r in rows) == 1
    assert sum(r['sft']['answer_correct'] for r in rows) == 2
    assert sum(r['sft']['finish_reason'] == 'length' for r in rows) == 20
    assert '<' not in data
    assert 'innerHTML' not in parser.blocks[1][1]
    assert "connect-src 'none'" in page
