import tempfile
import unittest
from pathlib import Path

from fid_to_spectra import _find_stage5_file


class Stage5InputSelectionTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.subject_dir = Path(self.temporary.name)
        self.stage_dir = self.subject_dir / 'stage5_water_removed'
        self.stage_dir.mkdir()

    def test_fft_is_not_a_fid(self):
        (self.stage_dir / 'RMS03_water_removed_fft.nii.gz').touch()
        with self.assertRaises(FileNotFoundError):
            _find_stage5_file(self.subject_dir, 'RMS03')

    def test_primary_fid_with_fft(self):
        primary = self.stage_dir / 'RMS03_water_removed_4.40_4.90.nii.gz'
        primary.touch()
        (self.stage_dir / 'RMS03_water_removed_fft.nii.gz').touch()
        (self.stage_dir / 'RMS03_water_removed_4.40_4.90_mag4d.nii.gz').touch()
        self.assertEqual(_find_stage5_file(self.subject_dir, 'RMS03'), primary)

    def test_multiple_primary_fids_are_rejected(self):
        (self.stage_dir / 'RMS03_water_removed_4.40_4.90.nii.gz').touch()
        (self.stage_dir / 'RMS03_water_removed_4.45_4.75.nii.gz').touch()
        with self.assertRaises(RuntimeError):
            _find_stage5_file(self.subject_dir, 'RMS03')


if __name__ == '__main__':
    unittest.main()