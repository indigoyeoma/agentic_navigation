"""Read-only access to ROS 2 MCAP recordings, such as the lab console's rosbags.

The console (ROS 2 Jazzy) records ``rosbag2`` directories with the MCAP storage
plugin and metadata version 9. ROS 2 Humble cannot open those: it ships no MCAP
plugin and predates that metadata version. This module reads the MCAP container
directly, needs no ROS installation and installs nothing:

* uncompressed chunks (the console's default), ``zstd`` chunks through the
  system ``libzstd`` and ``lz4`` chunks through the ``lz4`` module if present;
* messages are returned as the recorded CDR bytes, so a Humble node can publish
  them unchanged (``Publisher.publish(bytes)``) or decode them with
  ``rclpy.serialization.deserialize_message``. The standard message types
  (Image, PointCloud2, Imu, CameraInfo, TFMessage) are identical in Humble and
  Jazzy.

Files are only ever opened for reading.

Format reference: https://mcap.dev/spec
"""
from dataclasses import dataclass, field
import ctypes
import ctypes.util
import os
import struct

MAGIC = b'\x89MCAP0\r\n'
OP_HEADER, OP_FOOTER, OP_SCHEMA, OP_CHANNEL, OP_MESSAGE, OP_CHUNK, OP_DATA_END = 1, 2, 3, 4, 5, 6, 15
CDR_LE = b'\x00\x01'


class McapError(ValueError):
    pass


@dataclass(frozen=True)
class Channel:
    id: int
    topic: str
    schema: str                  # ROS type name, for example sensor_msgs/msg/Image
    encoding: str                # message encoding, cdr for ROS 2
    metadata: dict = field(default_factory=dict, compare=False)


@dataclass(frozen=True)
class BagMessage:
    channel: Channel
    log_time_ns: int             # when the recorder received it
    publish_time_ns: int
    data: bytes                  # serialized message as recorded (CDR)

    @property
    def topic(self):
        return self.channel.topic


def bag_files(path):
    """The ``.mcap`` files of a rosbag2 directory in split order, or ``[path]`` for one file."""
    path = os.path.expanduser(str(path))
    if os.path.isdir(path):
        files = sorted((name for name in os.listdir(path) if name.endswith('.mcap')),
                       key=_split_index)
        if not files:
            raise McapError(f'no .mcap file in {path}')
        return [os.path.join(path, name) for name in files]
    if not os.path.isfile(path):
        raise McapError(f'{path} does not exist')
    return [path]


def _split_index(name):
    stem = name[:-len('.mcap')]
    tail = stem.rsplit('_', 1)[-1]
    return (int(tail) if tail.isdigit() else -1, name)


# ---------------------------------------------------------------- decoding ----

class _Cursor:
    __slots__ = ('buf', 'pos')

    def __init__(self, buf, pos=0):
        self.buf, self.pos = buf, pos

    def take(self, fmt):
        values = struct.unpack_from(fmt, self.buf, self.pos)
        self.pos += struct.calcsize(fmt)
        return values if len(values) > 1 else values[0]

    def string(self):
        length = self.take('<I')
        value = bytes(self.buf[self.pos:self.pos+length]).decode('utf-8')
        self.pos += length
        return value

    def mapping(self):
        end = self.pos + 4 + self.take('<I')
        result = {}
        while self.pos < end:
            key = self.string()
            result[key] = self.string()
        return result


_ZSTD = None


def _zstd_decompress(data, size):
    global _ZSTD
    if _ZSTD is None:
        name = ctypes.util.find_library('zstd')
        if not name:
            raise McapError('zstd-compressed chunk, and the system libzstd was not found')
        _ZSTD = ctypes.CDLL(name)
        _ZSTD.ZSTD_decompress.restype = ctypes.c_size_t
        _ZSTD.ZSTD_decompress.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t]
        _ZSTD.ZSTD_isError.restype = ctypes.c_uint
        _ZSTD.ZSTD_isError.argtypes = [ctypes.c_size_t]
    out = ctypes.create_string_buffer(size)
    written = _ZSTD.ZSTD_decompress(out, size, bytes(data), len(data))
    if _ZSTD.ZSTD_isError(written) or written != size:
        raise McapError('zstd chunk failed to decompress')
    return out.raw


def _decompress(compression, data, size):
    if compression == '':
        return data
    if compression == 'zstd':
        return _zstd_decompress(data, size)
    if compression == 'lz4':
        try:
            import lz4.frame
        except ImportError as exc:
            raise McapError('lz4-compressed chunk, and the lz4 module is not installed') from exc
        return lz4.frame.decompress(bytes(data))
    raise McapError(f'unsupported chunk compression {compression!r}')


class _FileState:
    def __init__(self):
        self.schemas = {}            # id -> name
        self.channels = {}           # id -> Channel

    def record(self, op, body):
        """Handle a schema/channel record; returns a BagMessage for message records."""
        cursor = _Cursor(body)
        if op == OP_SCHEMA:
            schema_id = cursor.take('<H')
            self.schemas[schema_id] = cursor.string()
        elif op == OP_CHANNEL:
            channel_id, schema_id = cursor.take('<HH')
            topic = cursor.string()
            encoding = cursor.string()
            metadata = cursor.mapping()
            self.channels[channel_id] = Channel(channel_id, topic, self.schemas.get(schema_id, ''),
                                                encoding, metadata)
        elif op == OP_MESSAGE:
            channel_id, _sequence, log_time, publish_time = cursor.take('<HIQQ')
            channel = self.channels.get(channel_id)
            if channel is None:
                raise McapError(f'message on unknown channel {channel_id}')
            return BagMessage(channel, log_time, publish_time, bytes(body[cursor.pos:]))
        return None


def _records(buf):
    """(opcode, body) pairs of a record sequence held in memory."""
    pos, end = 0, len(buf)
    while pos + 9 <= end:
        op, length = struct.unpack_from('<BQ', buf, pos)
        pos += 9
        if pos + length > end:
            raise McapError('truncated record inside a chunk')
        yield op, memoryview(buf)[pos:pos+length]
        pos += length


def _iter_file(path, wanted):
    state = _FileState()
    with open(path, 'rb') as stream:                      # read-only, never modified
        if stream.read(8) != MAGIC:
            raise McapError(f'{path} is not an MCAP file')
        while True:
            head = stream.read(9)
            if len(head) < 9:
                return                                      # a recording cut short ends here
            op, length = struct.unpack('<BQ', head)
            if op in (OP_DATA_END, OP_FOOTER):
                return                                      # the summary section only repeats the data
            if op == OP_CHUNK:
                fixed = stream.read(32)
                if len(fixed) < 32:
                    return
                _start, _end, size, _crc, name_length = struct.unpack('<QQQII', fixed)
                compression = stream.read(name_length).decode('utf-8')
                (records_length,) = struct.unpack('<Q', stream.read(8))
                payload = stream.read(records_length)
                if len(payload) < records_length:
                    return
                rest = length - 32 - name_length - 8 - records_length
                if rest:
                    stream.seek(rest, os.SEEK_CUR)
                for inner_op, body in _records(_decompress(compression, payload, size)):
                    message = state.record(inner_op, body)
                    if message is not None and (wanted is None or message.channel.topic in wanted):
                        yield message
            elif op in (OP_SCHEMA, OP_CHANNEL, OP_MESSAGE):
                body = stream.read(length)
                if len(body) < length:
                    return
                message = state.record(op, body)
                if message is not None and (wanted is None or message.channel.topic in wanted):
                    yield message
            else:
                stream.seek(length, os.SEEK_CUR)


def iter_messages(path, topics=None):
    """Recorded messages of a bag directory or file, in recorded order.

    ``topics`` restricts the result to those topic names.
    """
    wanted = None if topics is None else set(topics)
    for name in bag_files(path):
        yield from _iter_file(name, wanted)


def summary(path):
    """``{topic: {'type', 'count', 'first_ns', 'last_ns'}}`` by reading the bag once."""
    topics = {}
    for message in iter_messages(path):
        entry = topics.setdefault(message.topic, {'type': message.channel.schema, 'count': 0,
                                                  'first_ns': message.log_time_ns,
                                                  'last_ns': message.log_time_ns})
        entry['count'] += 1
        entry['first_ns'] = min(entry['first_ns'], message.log_time_ns)
        entry['last_ns'] = max(entry['last_ns'], message.log_time_ns)
    return topics


# -------------------------------------------------- CDR header utilities ----

def cdr_header(data):
    """``(stamp_ns, frame_id)`` of a CDR message whose first field is std_msgs/Header."""
    if len(data) < 16 or bytes(data[:2]) != CDR_LE:
        raise McapError('not a little-endian CDR message')
    sec, nanosec, length = struct.unpack_from('<iII', data, 4)
    if nanosec >= 1_000_000_000 or length == 0 or 16 + length > len(data):
        raise McapError('message does not start with a valid header')
    frame = bytes(data[16:16+length-1]).decode('utf-8', errors='replace')
    return sec*1_000_000_000 + nanosec, frame


def with_header_stamp(data, stamp_ns):
    """A copy of a header-first CDR message with ``header.stamp`` replaced."""
    cdr_header(data)                                        # validates the layout
    if stamp_ns < 0:
        raise McapError('a header stamp cannot be negative')
    sec, nanosec = divmod(int(stamp_ns), 1_000_000_000)
    out = bytearray(data)
    struct.pack_into('<iI', out, 4, sec, nanosec)
    return bytes(out)
