"""Browser acceptance checks; no workload or cloud mutations.

Requires an isolated Playwright installation. Screenshots use the actual local
board; fabricated cases are browser-intercepted fixtures only.
"""
import argparse
import copy
import json
from pathlib import Path
import time

from playwright.sync_api import sync_playwright, expect


def verify(url, output):
    output.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        browser=playwright.chromium.launch()
        page=browser.new_page(viewport={'width':1440,'height':1100}, device_scale_factor=1)
        errors=[]
        page.on('pageerror',lambda error:errors.append(str(error)))
        page.goto(url,wait_until='networkidle')
        expect(page.locator('.task-card')).to_have_count(4)
        expect(page.locator('#infrastructure')).not_to_have_attribute('open','')
        assert page.locator('.task-card.training').count()==1
        assert page.locator('.task-card.inference').count()==3
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
        page.screenshot(path=str(output/'desktop.png'),full_page=True)
        snapshot=page.request.get(url+'/api/snapshot').json()
        assert len(snapshot['experiments'])==4
        training=next(e for e in snapshot['experiments'] if e['task_kind']=='training')
        assert training['progress']['total']==248
        assert all(e['task_kind']=='inference' for e in snapshot['experiments'] if 'olmo3' in e['experiment_id'])

        # The actual deployed shard structure, not a generic table fixture.
        details=page.locator('.replicas').filter(has_text='replica')
        assert details.count()>=2
        details.first.locator('summary').click()
        expect(details.first.locator('.shard-row')).to_have_count(1)
        details.first.locator('summary').focus()
        page.evaluate('refresh()')
        expect(details.first).to_have_attribute('open','')
        assert page.evaluate("document.activeElement.matches('.replicas > summary')")

        page.locator('#infrastructure > summary').click()
        page.get_by_role('tab',name='Resources',exact=True).click()
        expect(page.locator('#infrastructure-panel tbody tr').first).to_be_visible()
        page.get_by_label('Filter',exact=True).fill('no-such-tpu-board-verification')
        expect(page.get_by_text('No matching items.',exact=True)).to_be_visible()
        page.get_by_label('Filter',exact=True).fill('')
        page.get_by_role('tab',name='Resources',exact=True).focus()
        page.keyboard.press('ArrowRight')
        expect(page.get_by_role('tab',name='Attention',exact=True)).to_be_focused()

        # No current green activity may survive a failed fetch.
        page.route('**/api/snapshot',lambda route:route.abort())
        page.evaluate('refresh()')
        expect(page.locator('body')).to_have_class('disconnected')
        expect(page.locator('#banner')).to_be_visible()
        assert page.locator('.badge.progressing,.badge.active').count()==0
        page.screenshot(path=str(output/'disconnected.png'),full_page=True)
        page.unroute('**/api/snapshot')
        page.evaluate('refresh()')
        expect(page.locator('body')).not_to_have_class('disconnected')

        mobile=browser.new_page(viewport={'width':390,'height':844},device_scale_factor=1)
        mobile.on('pageerror',lambda error:errors.append(str(error)))
        mobile.goto(url,wait_until='networkidle')
        expect(mobile.locator('.task-card')).to_have_count(4)
        assert mobile.evaluate('document.documentElement.scrollWidth <= innerWidth')
        mobile.screenshot(path=str(output/'mobile.png'),full_page=True)

        # Stale/future activity and remote markup cannot become a live badge
        # or execute HTML, even if a malformed endpoint supplies them.
        fixture=copy.deepcopy(snapshot)
        first=fixture['experiments'][0]
        first['title']='<img src=x onerror="window.boardInjected=true">'
        first['activity']={'state':'PROGRESSING','label':'Progressing','observed_at':time.time()+600,'reason':'future clock'}
        page.route('**/api/snapshot',lambda route:route.fulfill(json=fixture))
        page.evaluate('refresh()')
        card=page.locator('.task-card').first
        assert card.locator('.task-title').inner_text()==first['title']
        assert card.locator('img').count()==0
        assert page.evaluate('window.boardInjected') is None
        assert card.locator('.badge.progressing').count()==0
        first['lifecycle']='COMPLETED'
        first['activity']={'state':'COMPLETED','label':'Completed','observed_at':time.time(),'reason':'Recorded completion'}
        first['progress']={'completed':12,'total':248,'observed_at':time.time()-900,'freshness':'stale'}
        for shard in first.get('shard_details',[]):
            shard['progress']=first['progress']
        page.evaluate('refresh()')
        assert 'Final recorded result' not in page.locator('.task-card').first.inner_text()
        assert not errors, errors
        browser.close()
    report={'passed':True,'checks':['four task cards','training optimizer steps','inference shard separation',
        'responsive desktop/mobile','replica expansion and focus','resource search and keyboard tabs',
        'disconnect downgrade and reconnect','future timestamp rejection','HTML injection prevention',
        'completion never relabels a partial counter as final'],
        'screenshots':['desktop.png','mobile.png','disconnected.png']}
    (output/'browser-checks.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--url',default='http://127.0.0.1:8788')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    verify(args.url,args.output)
