# Copyright 2015 Open Source Robotics Foundation, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os

from ament_pep257.main import main
import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get('AMENT_STRICT_PYTHON_LINT', '0') != '1',
    reason='Set AMENT_STRICT_PYTHON_LINT=1 to run ament_pep257 on wrapper sources.',
)


@pytest.mark.linter
@pytest.mark.pep257
def test_pep257():
    rc = main(argv=['depth_anything_v2_ros2', 'launch', 'test'])
    assert rc == 0, 'Found code style errors / warnings'
