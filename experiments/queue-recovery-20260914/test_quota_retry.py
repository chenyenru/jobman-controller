import unittest
from unittest.mock import patch
import recover_all_ongoing
from recover_v6e32 import Recovery

CORE="429: Quota limit 'TPUV5PPreemptiblePerProjectPerZoneForTPUAPI' has been exceeded. Limit: 1536 in zone us-east5-a."
RATE="429: Quota exceeded for quota metric 'Requests' and limit 'Requests per minute'"

class QuotaCooldown(unittest.TestCase):
 def call(self,error):
  c=recover_all_ongoing.AllOngoingRecovery.__new__(recover_all_ongoing.AllOngoingRecovery)
  with patch('concurrent_recovery.pace_api'),patch('concurrent_recovery.quota_cooldown') as cool,\
       patch.object(Recovery,'api',side_effect=RuntimeError(error)):
   with self.assertRaises(RuntimeError):c.api('POST','x')
  return cool.called
 def test_core_quota_does_not_pause_fleet(self):self.assertFalse(self.call(CORE))
 def test_rate_limit_still_pauses_fleet(self):self.assertTrue(self.call(RATE))

if __name__=='__main__':unittest.main()
