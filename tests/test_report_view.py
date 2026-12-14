import math
import unittest

import matplotlib.pyplot as plt

import analyzer
import report_view
from tests import get_shared_app


class TestSessionSummary(unittest.TestCase):
    def test_valid_session_summary_includes_all_metrics(self):
        ref = [440.0, 440.0, 0.0, 440.0]
        user = [440.0, 440.0 * (2.0 ** (100.0 / 1200.0)), 440.0, 0.0]
        score_result = analyzer.calculate_final_score(ref, user)

        summary = report_view.build_session_summary(score_result)
        self.assertEqual(summary["accuracy"], "50.0%")
        self.assertEqual(summary["tolerance"], "±50 cents")
        self.assertEqual(summary["mean_deviation"], "50.0 cents")
        self.assertEqual(summary["valid_comparisons"], "2")
        self.assertEqual(summary["ignored_frames"], "2")
        self.assertIn("50.0%", summary["headline"])
        self.assertIn("±50 cents", summary["headline"])
        self.assertIn("50.0 cents", summary["headline"])
        self.assertIn("Valid Comparisons: 2", summary["details"])
        self.assertIn("Ignored Frames: 2", summary["details"])

    def test_no_valid_comparisons_avoids_misleading_zero_percent(self):
        score_result = analyzer.calculate_final_score([440.0, 0.0, 523.25], [0.0, 0.0, 0.0])

        summary = report_view.build_session_summary(score_result)
        self.assertEqual(summary["accuracy"], "N/A")
        self.assertEqual(summary["mean_deviation"], "N/A")
        self.assertEqual(summary["tolerance"], "±50 cents")
        self.assertEqual(summary["valid_comparisons"], "0")
        self.assertEqual(summary["ignored_frames"], "3")
        self.assertIn("No valid pitch comparisons", summary["headline"])
        self.assertIn("±50 cents", summary["headline"])
        self.assertIn("Valid Comparisons: 0", summary["details"])
        self.assertIn("Ignored Frames: 3", summary["details"])
        self.assertNotIn("0.0%", summary["headline"])
        self.assertNotIn("0.0%", summary["details"])


class TestGraphSeriesPreparation(unittest.TestCase):
    def test_undetected_pitches_become_nan_gaps_and_timestamps_match_chunk_duration(self):
        times, values = report_view.prepare_pitch_series(
            [440.0, 0.0, -10.0, None, math.nan, 523.25],
            chunk_duration_sec=0.1,
        )
        self.assertEqual([round(t, 3) for t in times], [0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
        self.assertEqual(values[0], 440.0)
        self.assertTrue(all(math.isnan(v) for v in values[1:5]))
        self.assertEqual(values[5], 523.25)

    def test_custom_chunk_duration_scales_timestamps(self):
        times, values = report_view.prepare_pitch_series(
            [220.0, 440.0, 0.0],
            chunk_duration_sec=0.2,
        )
        self.assertEqual([round(t, 3) for t in times], [0.0, 0.2, 0.4])
        self.assertEqual(values[0], 220.0)
        self.assertEqual(values[1], 440.0)
        self.assertTrue(math.isnan(values[2]))

    def test_invalid_chunk_duration_raises(self):
        for bad in (0.0, -0.1, math.nan, math.inf, False, "0.1"):
            with self.assertRaises(ValueError):
                report_view.prepare_pitch_series([440.0], chunk_duration_sec=bad)


class TestTimeSeriesRows(unittest.TestCase):
    def test_undetected_pitches_and_cents_deviation_display_na(self):
        ref = [440.0, 0.0, 440.0, 0.0, 440.0, 440.0]
        user = [0.0, 440.0, 440.0, 0.0, 440.0, 440.0 * (2.0 ** (100.0 / 1200.0))]
        rows = report_view.build_time_series_rows(
            ref,
            user,
            chunk_duration_sec=0.1,
            interval_sec=0.1,
        )
        self.assertEqual(
            rows,
            [
                ("0.0", "440.0", "N/A", "N/A"),
                ("0.1", "N/A", "440.0", "N/A"),
                ("0.2", "440.0", "440.0", "+0.0"),
                ("0.3", "N/A", "N/A", "N/A"),
                ("0.4", "440.0", "440.0", "+0.0"),
                ("0.5", "440.0", "466.2", "+100.0"),
            ],
        )

    def test_half_second_interval_with_default_and_custom_chunk_durations(self):
        ref_default = [440.0] * 11
        user_default = [440.0] * 11
        rows_default = report_view.build_time_series_rows(
            ref_default,
            user_default,
            chunk_duration_sec=0.1,
            interval_sec=0.5,
        )
        self.assertEqual([r[0] for r in rows_default], ["0.0", "0.5", "1.0"])

        ref_custom = [220.0, 330.0, 440.0, 550.0, 660.0]
        user_custom = [
            220.0,
            330.0,
            440.0 * (2.0 ** (-100.0 / 1200.0)),
            550.0,
            660.0,
        ]
        rows_custom = report_view.build_time_series_rows(
            ref_custom,
            user_custom,
            chunk_duration_sec=0.25,
            interval_sec=0.5,
        )
        self.assertEqual(
            rows_custom,
            [
                ("0.0", "220.0", "220.0", "+0.0"),
                ("0.5", "440.0", "415.3", "-100.0"),
                ("1.0", "660.0", "660.0", "+0.0"),
            ],
        )

    def test_partial_and_mismatched_recordings_and_empty_data(self):
        # Partial recording shorter than 0.5s (3 chunks at 0.1s) -> 1 row at 0.0s.
        short_rows = report_view.build_time_series_rows([440.0, 440.0, 440.0], [440.0, 0.0, 440.0])
        self.assertEqual(short_rows, [("0.0", "440.0", "440.0", "+0.0")])

        # Non-multiple partial recording (7 chunks) with shorter user history (6 chunks).
        partial_rows = report_view.build_time_series_rows(
            [440.0] * 7,
            [440.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        )
        self.assertEqual(
            partial_rows,
            [
                ("0.0", "440.0", "440.0", "+0.0"),
                ("0.5", "440.0", "N/A", "N/A"),
            ],
        )

        self.assertEqual(report_view.build_time_series_rows([], []), [])

    def test_actual_table_interval_reflects_chunk_duration(self):
        self.assertEqual(report_view.resolve_table_sampling(0.1, 0.5), (5, 0.5))
        step_25, actual_25 = report_view.resolve_table_sampling(0.25, 0.5)
        self.assertEqual(step_25, 2)
        self.assertAlmostEqual(actual_25, 0.5, places=6)

        # 0.3s chunks cannot sample at 0.5s; nearest step=2 gives actual 0.6s intervals.
        step_30, actual_30 = report_view.resolve_table_sampling(0.3, 0.5)
        self.assertEqual(step_30, 2)
        self.assertAlmostEqual(actual_30, 0.6, places=6)

        rows = report_view.build_time_series_rows(
            [440.0] * 5,
            [440.0] * 5,
            chunk_duration_sec=0.3,
            interval_sec=0.5,
        )
        self.assertEqual([r[0] for r in rows], ["0.0", "0.6", "1.2"])
        self.assertEqual(
            report_view.format_table_title(0.1, 0.5),
            "Time-Series Data (0.5s Intervals)",
        )
        self.assertEqual(
            report_view.format_table_title(0.25, 0.5),
            "Time-Series Data (0.5s Intervals)",
        )
        title_30 = report_view.format_table_title(0.3, 0.5)
        self.assertEqual(title_30, "Time-Series Data (0.6s Intervals)")
        self.assertNotIn("0.5s", title_30)

    def test_timestamps_preserve_sub_tenth_precision(self):
        rows_25 = report_view.build_time_series_rows(
            [440.0] * 5,
            [440.0] * 5,
            chunk_duration_sec=0.25,
            interval_sec=0.25,
        )
        self.assertEqual([r[0] for r in rows_25], ["0.0", "0.25", "0.5", "0.75", "1.0"])
        self.assertEqual(
            report_view.format_table_title(0.25, 0.25),
            "Time-Series Data (0.25s Intervals)",
        )

        rows_125 = report_view.build_time_series_rows(
            [440.0] * 5,
            [440.0] * 5,
            chunk_duration_sec=0.125,
            interval_sec=0.125,
        )
        self.assertEqual([r[0] for r in rows_125], ["0.0", "0.125", "0.25", "0.375", "0.5"])

    def test_timestamps_preserve_sub_ten_thousandth_precision(self):
        rows = report_view.build_time_series_rows(
            [440.0] * 5,
            [440.0] * 5,
            chunk_duration_sec=0.00005,
            interval_sec=0.00005,
        )
        self.assertEqual(
            [r[0] for r in rows],
            ["0.0", "0.00005", "0.0001", "0.00015", "0.0002"],
        )
        self.assertEqual(
            report_view.format_table_title(0.00005, 0.00005),
            "Time-Series Data (0.00005s Intervals)",
        )


class TestReportWindow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = get_shared_app()

    def test_report_window_renders_gaps_labels_summary_and_table(self):
        ref = [440.0, 0.0, 440.0, 440.0, 440.0, 440.0, 440.0]
        user = [440.0, 440.0, 0.0, 440.0, 440.0, 0.0, 440.0]
        win = report_view.ReportWindow(
            self.root,
            ref,
            user,
            chunk_duration_sec=0.1,
            table_interval_sec=0.5,
        )
        self.root.update()

        try:
            self.assertIn("100.0%", win.summary_headline_label.cget("text"))
            self.assertIn("±50 cents", win.summary_headline_label.cget("text"))
            self.assertIn("Valid Comparisons: 4", win.summary_details_label.cget("text"))
            self.assertIn("Ignored Frames: 3", win.summary_details_label.cget("text"))

            ax1, ax2, ax3 = win.axes
            for ax in (ax1, ax2, ax3):
                self.assertEqual(ax.get_xlabel(), "Time (s)")
                self.assertEqual(ax.get_ylabel(), "Pitch (Hz)")

            ref_line, user_line = ax1.get_lines()
            self.assertTrue(math.isnan(ref_line.get_ydata()[1]))
            self.assertTrue(math.isnan(user_line.get_ydata()[2]))
            self.assertTrue(math.isnan(user_line.get_ydata()[5]))
            self.assertEqual(list(ref_line.get_xdata())[5], 0.5)

            table_win = win.open_data_table()
            self.root.update()
            self.assertTrue(table_win.winfo_exists())
            self.assertEqual(table_win.title(), "Time-Series Data (0.5s Intervals)")
            table_win.destroy()
        finally:
            plt.close(win.fig)
            win.destroy()

    def test_report_window_no_valid_comparisons_summary(self):
        win = report_view.ReportWindow(
            self.root,
            [440.0, 0.0, 523.25],
            [0.0, 0.0, 0.0],
        )
        self.root.update()

        try:
            headline = win.summary_headline_label.cget("text")
            details = win.summary_details_label.cget("text")
            self.assertIn("No valid pitch comparisons", headline)
            self.assertNotIn("0.0%", headline)
            self.assertIn("Valid Comparisons: 0", details)
            self.assertIn("Ignored Frames: 3", details)
        finally:
            plt.close(win.fig)
            win.destroy()


if __name__ == "__main__":
    unittest.main()
