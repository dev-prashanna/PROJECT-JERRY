"""Exercise UDP subscriptions and reassembly through real loopback sockets."""
import json
import socket
import threading
import unittest
import shutil
import subprocess
import tempfile
from pathlib import Path

from robot_control import UdpSensorClient, SensorError
from robot_control.udp_sensors import HEADER, SUBSCRIBE, CHUNK_SIZE


class FirmwareProtocolTests(unittest.TestCase):
    def test_firmware_header_matches_python_wire_format(self):
        compiler = shutil.which('g++')
        if compiler is None:
            self.skipTest('g++ unavailable')
        include = Path(__file__).resolve().parents[2]/'esp32-robot-controller/src'
        source = r'''
#include "UdpProtocol.h"
#include <cassert>
#include <cstdio>
int main(){
 using namespace UdpSensorProtocol;
 assert(isSubscription("JERRY_SENSORS_V1\n",17,17));
 assert(!isSubscription("JERRY_SENSORS_V1\n",16,17));
 assert(!isSubscription("JERRY_SENSORS_V1\n",17,18));
 assert(!isSubscription("MOVE 1 F 100\n",13,13));
 static_assert(CHUNK_SIZE+HEADER_SIZE+28<=576,"UDP packet exceeds MTU");
 uint8_t out[HEADER_SIZE];header(out,0x12345678,0xffffffff,2,3,1300);
 fwrite(out,1,sizeof(out),stdout);
}'''
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            (path/'probe.cpp').write_text(source)
            subprocess.run([compiler, '-std=c++11', '-I', str(include),
                            str(path/'probe.cpp'), '-o', str(path/'probe')], check=True)
            raw = subprocess.check_output([str(path/'probe')])
        self.assertEqual(HEADER.unpack(raw), (b'JRY1',0x12345678,0xffffffff,2,3,1300))


class UdpTests(unittest.TestCase):
    def setUp(self):
        self.server = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.server.bind(('127.0.0.1', 0))
        self.server.settimeout(.02)
        self.done = threading.Event()
        self.subscriptions = []
        self.drop = False
        self.session = 10
        self.sequence = 0xfffffffd
        self.client = UdpSensorClient('http://127.0.0.1',
                                      port=self.server.getsockname()[1], timeout=.35)
        self.thread = threading.Thread(target=self.serve, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.done.set()
        self.thread.join(1)
        self.client.close()
        self.server.close()

    def serve(self):
        peer = None
        while not self.done.is_set():
            try:
                request, peer = self.server.recvfrom(128)
                self.subscriptions.append(request)
            except socket.timeout:
                pass
            if peer is None:
                continue
            self.sequence = (self.sequence+1) & 0xffffffff
            data = {'schema_version': 1, 'sensors': {
                'ldr': {'valid': True, 'raw_adc': 1234},
                'dht': {'valid': False, 'temperature_c': None},
                'mpu6050': {'valid': False}, 'ultrasonic': {}},
                'padding': 'x'*1200, 'test_sequence': self.sequence,
                'test_session': self.session}
            raw = json.dumps(data).encode()
            count = (len(raw)+CHUNK_SIZE-1)//CHUNK_SIZE
            self.server.sendto(b'invalid packet', peer)
            for index in reversed(range(count)):
                if self.drop and index == 0:
                    continue
                packet = HEADER.pack(b'JRY1', self.session, self.sequence,
                                     index, count, len(raw))
                packet += raw[index*CHUNK_SIZE:(index+1)*CHUNK_SIZE]
                # Out-of-order and duplicate delivery must still reassemble once.
                self.server.sendto(packet, peer)
                self.server.sendto(packet, peer)

    def test_reordered_chunked_snapshots_and_no_control_commands(self):
        data = self.client.read()
        self.assertEqual(data['sensors']['ldr']['raw_adc'], 1234)
        self.assertIsNone(data['sensors']['dht']['temperature_c'])
        self.assertEqual(len(data['padding']), 1200)
        second = self.client.read()
        self.assertNotEqual(data['test_sequence'], second['test_sequence'])
        self.assertTrue(self.subscriptions)
        self.assertTrue(all(request == SUBSCRIBE for request in self.subscriptions))

    def test_missing_fragment_times_out_instead_of_returning_partial_state(self):
        self.drop = True
        with self.assertRaisesRegex(SensorError, 'timed out'):
            self.client.read()

    def test_reboot_session_and_sequence_wrap(self):
        for _ in range(5):
            self.client.read()
        self.session = 11
        self.sequence = 0
        data = self.client.read()
        # A previous-session packet already in flight may arrive first.
        if data['test_session'] != 11:
            data = self.client.read()
        self.assertEqual(data['test_session'], 11)


if __name__ == '__main__':
    unittest.main()
