import unittest

from tabulens.page_selection import PageSelection, PageSelectionError


class PageSelectionTests(unittest.TestCase):
    def test_all_pages(self):
        selection = PageSelection.from_payload({"mode": "all"})
        self.assertEqual(selection.resolve(4), [1, 2, 3, 4])

    def test_range(self):
        selection = PageSelection.from_payload(
            {"mode": "range", "start": 2, "end": 5}
        )
        self.assertEqual(selection.resolve(8), [2, 3, 4, 5])

    def test_specific_pages_and_ranges(self):
        selection = PageSelection.from_payload(
            {"mode": "pages", "pages": "1, 3, 5-7, 3"}
        )
        self.assertEqual(selection.resolve(10), [1, 3, 5, 6, 7])

    def test_rejects_page_past_document(self):
        selection = PageSelection.from_payload(
            {"mode": "pages", "pages": "1, 9"}
        )
        with self.assertRaises(PageSelectionError):
            selection.resolve(4)

    def test_rejects_descending_range(self):
        with self.assertRaises(PageSelectionError):
            PageSelection.from_payload({"mode": "pages", "pages": "5-2"})


if __name__ == "__main__":
    unittest.main()
