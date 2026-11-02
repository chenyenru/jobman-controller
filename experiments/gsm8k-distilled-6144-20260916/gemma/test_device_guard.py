import subprocess
import unittest
from device_guard import require_no_owners


class OwnershipResultTests(unittest.TestCase):
    def test_empty_no_owner_result(self):
        require_no_owners(subprocess.CompletedProcess([], 1, '', ''))

    def test_error_is_not_idle(self):
        for code, out, err in [(1, '', 'Cannot stat file: Permission denied'),
                                (1, '', 'sudo: a password is required'),
                                (0, '1234', ''), (1, '1234', ''), (2, '', '')]:
            with self.subTest(code=code, out=out, err=err):
                with self.assertRaises(RuntimeError):
                    require_no_owners(subprocess.CompletedProcess([], code, out, err))


if __name__ == '__main__':
    unittest.main()
