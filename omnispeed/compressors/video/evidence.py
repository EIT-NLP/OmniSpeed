"""Video evidence facts indexed by exact algorithm, backbone and phase.

Each cell is explicitly recorded; new registrations cannot borrow its evidence.
"""

from types import MappingProxyType
from omnispeed.core.support import EvidenceKind, EvidenceRecord


# key -> (kind, passed, recorded time) records
VIDEO_EVIDENCE = MappingProxyType({
    ('metok', 'llava_onevision', 'forward'): (
        (EvidenceKind.KERNEL, True, '2026-08-27T18:14:53+08:00'),
        (EvidenceKind.CPU_CONTRACT, True, '2026-08-27T18:14:53+08:00'),
        (EvidenceKind.REAL_CHECKPOINT, True, '2026-08-27T18:14:53+08:00'),
        (EvidenceKind.TRAIN_STEP, True, '2026-08-27T18:14:53+08:00'),
        (EvidenceKind.TRAIN_BACKWARD, True, '2026-08-27T18:14:53+08:00'),
        (EvidenceKind.CHECKPOINT_RELOAD, True, '2026-08-27T18:14:53+08:00'),
    ),
    ('metok', 'llava_onevision', 'generate'): (
        (EvidenceKind.KERNEL, True, '2026-08-26T15:11:52+08:00'),
        (EvidenceKind.CPU_CONTRACT, True, '2026-08-26T15:11:52+08:00'),
        (EvidenceKind.REAL_CHECKPOINT, True, '2026-08-26T15:11:52+08:00'),
    ),
    ('metok', 'qwen25_vl', 'forward'): (
        (EvidenceKind.KERNEL, True, '2026-08-27T22:22:08+08:00'),
        (EvidenceKind.CPU_CONTRACT, True, '2026-08-27T22:22:08+08:00'),
        (EvidenceKind.REAL_CHECKPOINT, True, '2026-08-27T22:22:08+08:00'),
        (EvidenceKind.TRAIN_STEP, True, '2026-08-27T22:22:08+08:00'),
        (EvidenceKind.TRAIN_BACKWARD, True, '2026-08-27T22:22:08+08:00'),
        (EvidenceKind.CHECKPOINT_RELOAD, True, '2026-08-27T22:22:08+08:00'),
    ),
    ('metok', 'qwen25_vl', 'generate'): (
        (EvidenceKind.KERNEL, True, '2026-08-26T16:16:23+08:00'),
        (EvidenceKind.CPU_CONTRACT, True, '2026-08-26T16:16:23+08:00'),
        (EvidenceKind.REAL_CHECKPOINT, True, '2026-08-26T16:16:23+08:00'),
    ),
    ('metok', 'qwen3_vl', 'forward'): (
        (EvidenceKind.KERNEL, True, '2026-08-27T19:19:40+08:00'),
        (EvidenceKind.CPU_CONTRACT, True, '2026-08-27T19:19:40+08:00'),
        (EvidenceKind.REAL_CHECKPOINT, True, '2026-08-27T19:19:40+08:00'),
        (EvidenceKind.TRAIN_STEP, True, '2026-08-27T19:19:40+08:00'),
        (EvidenceKind.TRAIN_BACKWARD, True, '2026-08-27T19:19:40+08:00'),
        (EvidenceKind.CHECKPOINT_RELOAD, True, '2026-08-27T19:19:40+08:00'),
    ),
    ('metok', 'qwen3_vl', 'generate'): (
        (EvidenceKind.KERNEL, True, '2026-08-26T17:12:17+08:00'),
        (EvidenceKind.CPU_CONTRACT, True, '2026-08-26T17:12:17+08:00'),
        (EvidenceKind.REAL_CHECKPOINT, True, '2026-08-26T17:12:17+08:00'),
    ),
    ('prunevid', 'llava_onevision', 'forward'): (
        (EvidenceKind.KERNEL, True, '2026-08-27T15:41:19+08:00'),
        (EvidenceKind.CPU_CONTRACT, True, '2026-08-27T15:41:19+08:00'),
        (EvidenceKind.REAL_CHECKPOINT, True, '2026-08-27T15:41:19+08:00'),
        (EvidenceKind.TRAIN_STEP, True, '2026-08-27T15:41:19+08:00'),
        (EvidenceKind.TRAIN_BACKWARD, True, '2026-08-27T15:41:19+08:00'),
        (EvidenceKind.CHECKPOINT_RELOAD, True, '2026-08-27T15:41:19+08:00'),
    ),
    ('prunevid', 'llava_onevision', 'generate'): (
        (EvidenceKind.KERNEL, True, '2026-08-26T12:14:13+08:00'),
        (EvidenceKind.CPU_CONTRACT, True, '2026-08-26T12:14:13+08:00'),
        (EvidenceKind.REAL_CHECKPOINT, True, '2026-08-26T12:14:13+08:00'),
    ),
    ('prunevid', 'qwen25_vl', 'forward'): (
        (EvidenceKind.KERNEL, True, '2026-08-27T16:41:33+08:00'),
        (EvidenceKind.CPU_CONTRACT, True, '2026-08-27T16:41:33+08:00'),
        (EvidenceKind.REAL_CHECKPOINT, True, '2026-08-27T16:41:33+08:00'),
        (EvidenceKind.TRAIN_STEP, True, '2026-08-27T16:41:33+08:00'),
        (EvidenceKind.TRAIN_BACKWARD, True, '2026-08-27T16:41:33+08:00'),
        (EvidenceKind.CHECKPOINT_RELOAD, True, '2026-08-27T16:41:33+08:00'),
    ),
    ('prunevid', 'qwen25_vl', 'generate'): (
        (EvidenceKind.KERNEL, True, '2026-08-26T13:11:22+08:00'),
        (EvidenceKind.CPU_CONTRACT, True, '2026-08-26T13:11:22+08:00'),
        (EvidenceKind.REAL_CHECKPOINT, True, '2026-08-26T13:11:22+08:00'),
    ),
    ('prunevid', 'qwen3_vl', 'forward'): (
        (EvidenceKind.KERNEL, True, '2026-08-27T17:13:34+08:00'),
        (EvidenceKind.CPU_CONTRACT, True, '2026-08-27T17:13:34+08:00'),
        (EvidenceKind.REAL_CHECKPOINT, True, '2026-08-27T17:13:34+08:00'),
        (EvidenceKind.TRAIN_STEP, True, '2026-08-27T17:13:34+08:00'),
        (EvidenceKind.TRAIN_BACKWARD, True, '2026-08-27T17:13:34+08:00'),
        (EvidenceKind.CHECKPOINT_RELOAD, True, '2026-08-27T17:13:34+08:00'),
    ),
    ('prunevid', 'qwen3_vl', 'generate'): (
        (EvidenceKind.KERNEL, True, '2026-08-26T14:02:07+08:00'),
        (EvidenceKind.CPU_CONTRACT, True, '2026-08-26T14:02:07+08:00'),
        (EvidenceKind.REAL_CHECKPOINT, True, '2026-08-26T14:02:07+08:00'),
    ),
    ('visionzip', 'llava_onevision', 'forward'): (
        (EvidenceKind.KERNEL, True, '2026-08-27T12:20:27+08:00'),
        (EvidenceKind.CPU_CONTRACT, True, '2026-08-27T12:20:27+08:00'),
        (EvidenceKind.REAL_CHECKPOINT, True, '2026-08-27T12:20:27+08:00'),
        (EvidenceKind.TRAIN_STEP, True, '2026-08-27T12:20:27+08:00'),
        (EvidenceKind.TRAIN_BACKWARD, True, '2026-08-27T12:20:27+08:00'),
        (EvidenceKind.CHECKPOINT_RELOAD, True, '2026-08-27T12:20:27+08:00'),
    ),
    ('visionzip', 'llava_onevision', 'generate'): (
        (EvidenceKind.KERNEL, True, '2026-08-26T08:02:07+08:00'),
        (EvidenceKind.CPU_CONTRACT, True, '2026-08-26T08:02:07+08:00'),
        (EvidenceKind.REAL_CHECKPOINT, True, '2026-08-26T08:02:07+08:00'),
    ),
    ('visionzip', 'qwen25_vl', 'forward'): (
        (EvidenceKind.KERNEL, True, '2026-08-27T13:13:15+08:00'),
        (EvidenceKind.CPU_CONTRACT, True, '2026-08-27T13:13:15+08:00'),
        (EvidenceKind.REAL_CHECKPOINT, True, '2026-08-27T13:13:15+08:00'),
        (EvidenceKind.TRAIN_STEP, True, '2026-08-27T13:13:15+08:00'),
        (EvidenceKind.TRAIN_BACKWARD, True, '2026-08-27T13:13:15+08:00'),
        (EvidenceKind.CHECKPOINT_RELOAD, True, '2026-08-27T13:13:15+08:00'),
    ),
    ('visionzip', 'qwen25_vl', 'generate'): (
        (EvidenceKind.KERNEL, True, '2026-08-26T08:38:16+08:00'),
        (EvidenceKind.CPU_CONTRACT, True, '2026-08-26T08:38:16+08:00'),
        (EvidenceKind.REAL_CHECKPOINT, True, '2026-08-26T08:38:16+08:00'),
    ),
    ('visionzip', 'qwen3_vl', 'forward'): (
        (EvidenceKind.KERNEL, True, '2026-08-27T13:40:54+08:00'),
        (EvidenceKind.CPU_CONTRACT, True, '2026-08-27T13:40:54+08:00'),
        (EvidenceKind.REAL_CHECKPOINT, True, '2026-08-27T13:40:54+08:00'),
        (EvidenceKind.TRAIN_STEP, True, '2026-08-27T13:40:54+08:00'),
        (EvidenceKind.TRAIN_BACKWARD, True, '2026-08-27T13:40:54+08:00'),
        (EvidenceKind.CHECKPOINT_RELOAD, True, '2026-08-27T13:40:54+08:00'),
    ),
    ('visionzip', 'qwen3_vl', 'generate'): (
        (EvidenceKind.KERNEL, True, '2026-08-26T09:24:05+08:00'),
        (EvidenceKind.CPU_CONTRACT, True, '2026-08-26T09:24:05+08:00'),
        (EvidenceKind.REAL_CHECKPOINT, True, '2026-08-26T09:24:05+08:00'),
    ),
    ('fastvid', 'llava_onevision', 'forward'): (
        (EvidenceKind.KERNEL, True, '2026-08-27T14:02:50+08:00'),
        (EvidenceKind.CPU_CONTRACT, True, '2026-08-27T14:02:50+08:00'),
        (EvidenceKind.REAL_CHECKPOINT, True, '2026-08-27T14:02:50+08:00'),
        (EvidenceKind.TRAIN_STEP, True, '2026-08-27T14:02:50+08:00'),
        (EvidenceKind.TRAIN_BACKWARD, True, '2026-08-27T14:02:50+08:00'),
        (EvidenceKind.CHECKPOINT_RELOAD, True, '2026-08-27T14:02:50+08:00'),
    ),
    ('fastvid', 'llava_onevision', 'generate'): (
        (EvidenceKind.KERNEL, True, '2026-08-26T10:02:52+08:00'),
        (EvidenceKind.CPU_CONTRACT, True, '2026-08-26T10:02:52+08:00'),
        (EvidenceKind.REAL_CHECKPOINT, True, '2026-08-26T10:02:52+08:00'),
    ),
    ('fastvid', 'qwen25_vl', 'forward'): (
        (EvidenceKind.KERNEL, True, '2026-08-27T22:12:33+08:00'),
        (EvidenceKind.CPU_CONTRACT, True, '2026-08-27T22:12:33+08:00'),
        (EvidenceKind.REAL_CHECKPOINT, True, '2026-08-27T22:12:33+08:00'),
        (EvidenceKind.TRAIN_STEP, True, '2026-08-27T22:12:33+08:00'),
        (EvidenceKind.TRAIN_BACKWARD, True, '2026-08-27T22:12:33+08:00'),
        (EvidenceKind.CHECKPOINT_RELOAD, True, '2026-08-27T22:12:33+08:00'),
    ),
    ('fastvid', 'qwen25_vl', 'generate'): (
        (EvidenceKind.KERNEL, True, '2026-08-26T10:44:00+08:00'),
        (EvidenceKind.CPU_CONTRACT, True, '2026-08-26T10:44:00+08:00'),
        (EvidenceKind.REAL_CHECKPOINT, True, '2026-08-26T10:44:00+08:00'),
    ),
    ('fastvid', 'qwen3_vl', 'forward'): (
        (EvidenceKind.KERNEL, True, '2026-08-27T15:00:11+08:00'),
        (EvidenceKind.CPU_CONTRACT, True, '2026-08-27T15:00:11+08:00'),
        (EvidenceKind.REAL_CHECKPOINT, True, '2026-08-27T15:00:11+08:00'),
        (EvidenceKind.TRAIN_STEP, True, '2026-08-27T15:00:11+08:00'),
        (EvidenceKind.TRAIN_BACKWARD, True, '2026-08-27T15:00:11+08:00'),
        (EvidenceKind.CHECKPOINT_RELOAD, True, '2026-08-27T15:00:11+08:00'),
    ),
    ('fastvid', 'qwen3_vl', 'generate'): (
        (EvidenceKind.KERNEL, True, '2026-08-26T11:26:20+08:00'),
        (EvidenceKind.CPU_CONTRACT, True, '2026-08-26T11:26:20+08:00'),
        (EvidenceKind.REAL_CHECKPOINT, True, '2026-08-26T11:26:20+08:00'),
    ),
    ('vqtoken', 'llava_onevision', 'forward'): (
        (EvidenceKind.KERNEL, True, '2026-08-28T00:18:00+08:00'),
        (EvidenceKind.CPU_CONTRACT, True, '2026-08-28T00:18:00+08:00'),
        (EvidenceKind.REAL_CHECKPOINT, True, '2026-08-28T00:18:00+08:00'),
        (EvidenceKind.TRAIN_STEP, True, '2026-08-28T00:18:00+08:00'),
        (EvidenceKind.TRAIN_BACKWARD, True, '2026-08-28T00:18:00+08:00'),
        (EvidenceKind.CHECKPOINT_RELOAD, True, '2026-08-28T00:18:00+08:00'),
    ),
    ('vqtoken', 'llava_onevision', 'generate'): (
        (EvidenceKind.KERNEL, True, '2026-08-26T06:06:43+08:00'),
        (EvidenceKind.CPU_CONTRACT, True, '2026-08-26T06:06:43+08:00'),
        (EvidenceKind.REAL_CHECKPOINT, True, '2026-08-26T06:06:43+08:00'),
    ),
    ('vqtoken', 'qwen25_vl', 'forward'): (
        (EvidenceKind.KERNEL, True, '2026-08-27T11:24:00+08:00'),
        (EvidenceKind.CPU_CONTRACT, True, '2026-08-27T11:24:00+08:00'),
        (EvidenceKind.REAL_CHECKPOINT, True, '2026-08-27T11:24:00+08:00'),
        (EvidenceKind.TRAIN_STEP, True, '2026-08-27T11:24:00+08:00'),
        (EvidenceKind.TRAIN_BACKWARD, True, '2026-08-27T11:24:00+08:00'),
        (EvidenceKind.CHECKPOINT_RELOAD, True, '2026-08-27T11:24:00+08:00'),
    ),
    ('vqtoken', 'qwen25_vl', 'generate'): (
        (EvidenceKind.KERNEL, True, '2026-08-26T06:53:09+08:00'),
        (EvidenceKind.CPU_CONTRACT, True, '2026-08-26T06:53:09+08:00'),
        (EvidenceKind.REAL_CHECKPOINT, True, '2026-08-26T06:53:09+08:00'),
    ),
    ('vqtoken', 'qwen3_vl', 'forward'): (
        (EvidenceKind.KERNEL, True, '2026-08-27T11:53:00+08:00'),
        (EvidenceKind.CPU_CONTRACT, True, '2026-08-27T11:53:00+08:00'),
        (EvidenceKind.REAL_CHECKPOINT, True, '2026-08-27T11:53:00+08:00'),
        (EvidenceKind.TRAIN_STEP, True, '2026-08-27T11:53:00+08:00'),
        (EvidenceKind.TRAIN_BACKWARD, True, '2026-08-27T11:53:00+08:00'),
        (EvidenceKind.CHECKPOINT_RELOAD, True, '2026-08-27T11:53:00+08:00'),
    ),
    ('vqtoken', 'qwen3_vl', 'generate'): (
        (EvidenceKind.KERNEL, True, '2026-08-26T07:36:00+08:00'),
        (EvidenceKind.CPU_CONTRACT, True, '2026-08-26T07:36:00+08:00'),
        (EvidenceKind.REAL_CHECKPOINT, True, '2026-08-26T07:36:00+08:00'),
    ),
    ('dytok', 'llava_onevision', 'forward'): (
        (EvidenceKind.KERNEL, True, '2026-08-27T20:03:22+08:00'),
        (EvidenceKind.CPU_CONTRACT, True, '2026-08-27T20:03:22+08:00'),
        (EvidenceKind.REAL_CHECKPOINT, True, '2026-08-27T20:03:22+08:00'),
        (EvidenceKind.TRAIN_STEP, True, '2026-08-27T20:03:22+08:00'),
        (EvidenceKind.TRAIN_BACKWARD, True, '2026-08-27T20:03:22+08:00'),
        (EvidenceKind.CHECKPOINT_RELOAD, True, '2026-08-27T20:03:22+08:00'),
    ),
    ('dytok', 'llava_onevision', 'generate'): (
        (EvidenceKind.KERNEL, True, '2026-08-26T18:00:16+08:00'),
        (EvidenceKind.CPU_CONTRACT, True, '2026-08-26T18:00:16+08:00'),
        (EvidenceKind.REAL_CHECKPOINT, True, '2026-08-26T18:00:16+08:00'),
    ),
    ('dytok', 'qwen25_vl', 'forward'): (
        (EvidenceKind.KERNEL, True, '2026-08-27T20:40:48+08:00'),
        (EvidenceKind.CPU_CONTRACT, True, '2026-08-27T20:40:48+08:00'),
        (EvidenceKind.REAL_CHECKPOINT, True, '2026-08-27T20:40:48+08:00'),
        (EvidenceKind.TRAIN_STEP, True, '2026-08-27T20:40:48+08:00'),
        (EvidenceKind.TRAIN_BACKWARD, True, '2026-08-27T20:40:48+08:00'),
        (EvidenceKind.CHECKPOINT_RELOAD, True, '2026-08-27T20:40:48+08:00'),
    ),
    ('dytok', 'qwen25_vl', 'generate'): (
        (EvidenceKind.KERNEL, True, '2026-08-26T20:52:05+08:00'),
        (EvidenceKind.CPU_CONTRACT, True, '2026-08-26T20:52:05+08:00'),
        (EvidenceKind.REAL_CHECKPOINT, True, '2026-08-26T20:52:05+08:00'),
    ),
    ('dytok', 'qwen3_vl', 'forward'): (
        (EvidenceKind.KERNEL, True, '2026-08-27T21:25:14+08:00'),
        (EvidenceKind.CPU_CONTRACT, True, '2026-08-27T21:25:14+08:00'),
        (EvidenceKind.REAL_CHECKPOINT, True, '2026-08-27T21:25:14+08:00'),
        (EvidenceKind.TRAIN_STEP, True, '2026-08-27T21:25:14+08:00'),
        (EvidenceKind.TRAIN_BACKWARD, True, '2026-08-27T21:25:14+08:00'),
        (EvidenceKind.CHECKPOINT_RELOAD, True, '2026-08-27T21:25:14+08:00'),
    ),
    ('dytok', 'qwen3_vl', 'generate'): (
        (EvidenceKind.KERNEL, True, '2026-08-27T09:24:35+08:00'),
        (EvidenceKind.CPU_CONTRACT, True, '2026-08-27T09:24:35+08:00'),
        (EvidenceKind.REAL_CHECKPOINT, True, '2026-08-27T09:24:35+08:00'),
    ),
    ('longvu', 'llava_onevision', 'forward'): (
        (EvidenceKind.KERNEL, True, '2026-09-06T20:27:38Z'),
        (EvidenceKind.CPU_CONTRACT, True, '2026-09-06T20:27:38Z'),
        (EvidenceKind.REAL_CHECKPOINT, True, '2026-09-06T20:27:38Z'),
        (EvidenceKind.TRAIN_STEP, True, '2026-09-06T20:27:38Z'),
        (EvidenceKind.TRAIN_BACKWARD, True, '2026-09-06T20:27:38Z'),
        (EvidenceKind.CHECKPOINT_RELOAD, True, '2026-09-06T20:27:38Z'),
    ),
    ('longvu', 'llava_onevision', 'generate'): (
        (EvidenceKind.KERNEL, True, '2026-08-28T16:13:29+08:00'),
        (EvidenceKind.CPU_CONTRACT, True, '2026-08-28T16:13:29+08:00'),
        (EvidenceKind.REAL_CHECKPOINT, True, '2026-08-28T16:13:29+08:00'),
    ),
    ('longvu', 'qwen25_vl', 'forward'): (
        (EvidenceKind.KERNEL, True, '2026-09-06T20:29:29Z'),
        (EvidenceKind.CPU_CONTRACT, True, '2026-09-06T20:29:29Z'),
        (EvidenceKind.REAL_CHECKPOINT, True, '2026-09-06T20:29:29Z'),
        (EvidenceKind.TRAIN_STEP, True, '2026-09-06T20:29:29Z'),
        (EvidenceKind.TRAIN_BACKWARD, True, '2026-09-06T20:29:29Z'),
        (EvidenceKind.CHECKPOINT_RELOAD, True, '2026-09-06T20:29:29Z'),
    ),
    ('longvu', 'qwen25_vl', 'generate'): (
        (EvidenceKind.KERNEL, True, '2026-08-28T16:43:28+08:00'),
        (EvidenceKind.CPU_CONTRACT, True, '2026-08-28T16:43:28+08:00'),
        (EvidenceKind.REAL_CHECKPOINT, True, '2026-08-28T16:43:28+08:00'),
    ),
    ('longvu', 'qwen3_vl', 'forward'): (
        (EvidenceKind.KERNEL, True, '2026-09-06T20:32:29Z'),
        (EvidenceKind.CPU_CONTRACT, True, '2026-09-06T20:32:29Z'),
        (EvidenceKind.REAL_CHECKPOINT, True, '2026-09-06T20:32:29Z'),
        (EvidenceKind.TRAIN_STEP, True, '2026-09-06T20:32:29Z'),
        (EvidenceKind.TRAIN_BACKWARD, True, '2026-09-06T20:32:29Z'),
        (EvidenceKind.CHECKPOINT_RELOAD, True, '2026-09-06T20:32:29Z'),
    ),
    ('longvu', 'qwen3_vl', 'generate'): (
        (EvidenceKind.KERNEL, True, '2026-08-28T17:13:12+08:00'),
        (EvidenceKind.CPU_CONTRACT, True, '2026-08-28T17:13:12+08:00'),
        (EvidenceKind.REAL_CHECKPOINT, True, '2026-08-28T17:13:12+08:00'),
    ),
    ('llamavid', 'llava_onevision', 'forward'): (
        (EvidenceKind.KERNEL, True, '2026-09-06T20:27:19Z'),
        (EvidenceKind.CPU_CONTRACT, True, '2026-09-06T20:27:19Z'),
        (EvidenceKind.REAL_CHECKPOINT, True, '2026-09-06T20:27:19Z'),
        (EvidenceKind.TRAIN_STEP, True, '2026-09-06T20:27:19Z'),
        (EvidenceKind.TRAIN_BACKWARD, True, '2026-09-06T20:27:19Z'),
        (EvidenceKind.CHECKPOINT_RELOAD, True, '2026-09-06T20:27:19Z'),
    ),
    ('llamavid', 'llava_onevision', 'generate'): (
        (EvidenceKind.KERNEL, True, '2026-08-28T19:40:00+08:00'),
        (EvidenceKind.CPU_CONTRACT, True, '2026-08-28T19:40:00+08:00'),
        (EvidenceKind.REAL_CHECKPOINT, True, '2026-08-28T19:40:00+08:00'),
    ),
    ('llamavid', 'qwen25_vl', 'forward'): (
        (EvidenceKind.KERNEL, True, '2026-09-06T20:29:27Z'),
        (EvidenceKind.CPU_CONTRACT, True, '2026-09-06T20:29:27Z'),
        (EvidenceKind.REAL_CHECKPOINT, True, '2026-09-06T20:29:27Z'),
        (EvidenceKind.TRAIN_STEP, True, '2026-09-06T20:29:27Z'),
        (EvidenceKind.TRAIN_BACKWARD, True, '2026-09-06T20:29:27Z'),
        (EvidenceKind.CHECKPOINT_RELOAD, True, '2026-09-06T20:29:27Z'),
    ),
    ('llamavid', 'qwen25_vl', 'generate'): (
        (EvidenceKind.KERNEL, True, '2026-09-06T20:17:11Z'),
        (EvidenceKind.CPU_CONTRACT, True, '2026-09-06T20:17:11Z'),
        (EvidenceKind.REAL_CHECKPOINT, True, '2026-09-06T20:17:11Z'),
    ),
    ('llamavid', 'qwen3_vl', 'forward'): (
        (EvidenceKind.KERNEL, True, '2026-09-06T20:32:24Z'),
        (EvidenceKind.CPU_CONTRACT, True, '2026-09-06T20:32:24Z'),
        (EvidenceKind.REAL_CHECKPOINT, True, '2026-09-06T20:32:24Z'),
        (EvidenceKind.TRAIN_STEP, True, '2026-09-06T20:32:24Z'),
        (EvidenceKind.TRAIN_BACKWARD, True, '2026-09-06T20:32:24Z'),
        (EvidenceKind.CHECKPOINT_RELOAD, True, '2026-09-06T20:32:24Z'),
    ),
    ('llamavid', 'qwen3_vl', 'generate'): (
        (EvidenceKind.KERNEL, True, '2026-09-06T20:17:01Z'),
        (EvidenceKind.CPU_CONTRACT, True, '2026-09-06T20:17:01Z'),
        (EvidenceKind.REAL_CHECKPOINT, True, '2026-09-06T20:17:01Z'),
    ),
    ('dycoke', 'llava_onevision', 'forward'): (
        (EvidenceKind.KERNEL, True, '2026-08-28T15:28:41+08:00'),
        (EvidenceKind.CPU_CONTRACT, True, '2026-08-28T15:28:41+08:00'),
        (EvidenceKind.REAL_CHECKPOINT, True, '2026-08-28T15:28:41+08:00'),
        (EvidenceKind.TRAIN_STEP, True, '2026-08-28T15:28:41+08:00'),
        (EvidenceKind.TRAIN_BACKWARD, True, '2026-08-28T15:28:41+08:00'),
        (EvidenceKind.CHECKPOINT_RELOAD, True, '2026-08-28T15:28:41+08:00'),
    ),
    ('dycoke', 'llava_onevision', 'generate'): (
        (EvidenceKind.KERNEL, True, '2026-08-27T09:50:34+08:00'),
        (EvidenceKind.CPU_CONTRACT, True, '2026-08-27T09:50:34+08:00'),
        (EvidenceKind.REAL_CHECKPOINT, True, '2026-08-27T09:50:34+08:00'),
    ),
    ('dycoke', 'qwen25_vl', 'forward'): (
        (EvidenceKind.KERNEL, True, '2026-08-28T15:28:41+08:00'),
        (EvidenceKind.CPU_CONTRACT, True, '2026-08-28T15:28:41+08:00'),
        (EvidenceKind.REAL_CHECKPOINT, True, '2026-08-28T15:28:41+08:00'),
        (EvidenceKind.TRAIN_STEP, True, '2026-08-28T15:28:41+08:00'),
        (EvidenceKind.TRAIN_BACKWARD, True, '2026-08-28T15:28:41+08:00'),
        (EvidenceKind.CHECKPOINT_RELOAD, True, '2026-08-28T15:28:41+08:00'),
    ),
    ('dycoke', 'qwen25_vl', 'generate'): (
        (EvidenceKind.KERNEL, True, '2026-08-27T10:13:51+08:00'),
        (EvidenceKind.CPU_CONTRACT, True, '2026-08-27T10:13:51+08:00'),
        (EvidenceKind.REAL_CHECKPOINT, True, '2026-08-27T10:13:51+08:00'),
    ),
    ('dycoke', 'qwen3_vl', 'forward'): (
        (EvidenceKind.KERNEL, True, '2026-08-28T15:28:41+08:00'),
        (EvidenceKind.CPU_CONTRACT, True, '2026-08-28T15:28:41+08:00'),
        (EvidenceKind.REAL_CHECKPOINT, True, '2026-08-28T15:28:41+08:00'),
        (EvidenceKind.TRAIN_STEP, True, '2026-08-28T15:28:41+08:00'),
        (EvidenceKind.TRAIN_BACKWARD, True, '2026-08-28T15:28:41+08:00'),
        (EvidenceKind.CHECKPOINT_RELOAD, True, '2026-08-28T15:28:41+08:00'),
    ),
    ('dycoke', 'qwen3_vl', 'generate'): (
        (EvidenceKind.KERNEL, True, '2026-08-27T10:39:23+08:00'),
        (EvidenceKind.CPU_CONTRACT, True, '2026-08-27T10:39:23+08:00'),
        (EvidenceKind.REAL_CHECKPOINT, True, '2026-08-27T10:39:23+08:00'),
    ),
})


def video_evidence(algorithm: str, backbone: str, phase: str) -> tuple[EvidenceRecord, ...]:
    """Project only explicitly recorded evidence facts into support gates."""
    return tuple(
        EvidenceRecord(kind=kind, passed=passed, recorded_at=recorded_at)
        for kind, passed, recorded_at in VIDEO_EVIDENCE.get((algorithm, backbone, phase), ())
    )
