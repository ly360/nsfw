"""离线回归测试，不需要下载分类模型。"""

import io
import unittest

import cv2
import numpy as np
from PIL import Image

from app.audit import combine, filter_nudenet
from app.images import decode_image
from app.models import ModelBundle


def png(array):
    return cv2.imencode(".png", array)[1].tobytes()


class AuditTests(unittest.TestCase):
    labels = ["FEMALE_BREAST_EXPOSED"]

    def test_sexy_does_not_contribute(self):
        result = combine(.99, .99, .9, self.labels, {"sexy": .9, "porn": .1})
        self.assertEqual(result.verdict, "SAFE")
        self.assertAlmostEqual(result.luke_nsfw_score, .1)

    def test_requires_local_and_global_evidence(self):
        self.assertEqual(combine(.99, .99, 0, [], {"porn": .99}).verdict, "SAFE")
        self.assertEqual(combine(.1, .1, .9, self.labels, {"porn": .99}).verdict, "SAFE")
        self.assertEqual(combine(0, .52, .85, self.labels, {"neutral": 1}).verdict, "SAFE")
        self.assertEqual(filter_nudenet([{"class": self.labels[0], "score": .1}]), (0, []))

    def test_explicit_classes(self):
        for label in ("porn", "hentai"):
            self.assertEqual(combine(.9, 0, .8, self.labels, {label: .9}).verdict, "NSFW")

    def test_16bit_grayscale(self):
        image = decode_image(png(np.array([[0, 32768, 65535]], np.uint16)))
        self.assertEqual(list(image.getchannel("R").tobytes()), [0, 128, 255])

    def test_16bit_color_and_channel_order(self):
        from unittest.mock import Mock
        bgr = np.array([[[12, 80, 240]]], np.uint8)
        image = decode_image(png(bgr.astype(np.uint16) * 257))
        bundle = Mock()
        ModelBundle.nudenet_detect(bundle, image)
        actual = bundle.nude_detector.detect.call_args.args[0]
        self.assertEqual(actual.dtype, np.uint8)
        np.testing.assert_array_equal(actual, bgr)

    def test_transparent_pixels(self):
        image = decode_image(png(np.array([[[12, 80, 240, 0]]], np.uint8)))
        self.assertEqual(image.getpixel((0, 0)), (255, 255, 255))

    def test_orientation(self):
        buf = io.BytesIO()
        exif = Image.Exif()
        exif[274] = 6
        Image.new("RGB", (4, 2)).save(buf, "JPEG", exif=exif)
        self.assertEqual(decode_image(buf.getvalue()).size, (2, 4))
