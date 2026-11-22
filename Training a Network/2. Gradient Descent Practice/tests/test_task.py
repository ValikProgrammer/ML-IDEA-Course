import sys
import unittest

sys.path.append('..')

import utils

# Registering the test case
class TestCase(unittest.TestCase):
    pass

# Checking the task
status = utils.checker.check_code_task()

# Registering tests from the test case
utils.checker.build_tests_from_status(TestCase, status)

