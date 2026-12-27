import copy
import inspect
import unittest

from lab.browser_agent import BROWSER_AGENT_SYSTEM, BrowserNavigationAgent
from lab.browser import IsolatedChrome
from lab.browser_session import BrowserTaskSession


def publication_catalog_snapshot():
    elements = []
    for index in range(48):
        row, column = divmod(index, 8)
        elements.append({
            "id": index,
            "region_id": "region-2",
            "tag": "button",
            "role": "gridcell",
            "text": f"Publication {index + 1}",
            "type": "",
            "href": "",
            "rect": {"x": 70 + column * 90, "y": 130 + row * 55, "width": 82, "height": 44},
            "disabled": index == 47,
            "checked": False,
            "selected": index == 3,
            "editable": False,
        })
    for index, label in enumerate(("Sort", "Newest", "Oldest", "Format", "Journal", "Author", "Clear", "Apply")):
        element_id = 48 + index
        elements.append({
            "id": element_id,
            "region_id": "region-3",
            "tag": "button",
            "role": "button",
            "text": label,
            "type": "",
            "href": "",
            "rect": {"x": 24 + index * 52, "y": 20, "width": 48, "height": 32},
            "disabled": index == 7,
            "checked": False,
            "selected": index == 1,
            "editable": False,
        })
    return {
        "title": "Publications",
        "url": "https://example.com/catalog",
        "text": "Publication catalog",
        "viewport": {"width": 1200, "height": 900},
        "elements": elements,
        "regions": [
            {
                "id": "region-1", "parent_id": None, "tag": "main", "role": "main", "label": "",
                "rect": {"x": 0, "y": 0, "width": 1100, "height": 820},
                "control_ids": [999], "child_region_ids": ["invented"],
            },
            {
                "id": "region-2", "parent_id": "region-1", "tag": "div", "role": "grid", "label": "Publication results",
                "rect": {"x": 50, "y": 100, "width": 800, "height": 650},
                "control_ids": [], "child_region_ids": [],
            },
            {
                "id": "region-3", "parent_id": "region-1", "tag": "div", "role": "toolbar", "label": "Browse and sort",
                "rect": {"x": 10, "y": 10, "width": 440, "height": 60},
                "control_ids": [], "child_region_ids": [],
            },
        ],
        "regionsTruncated": False,
        "visibleRegions": 3,
        "surfaces": [
            {
                "id": "surface-0", "nodeIndex": 100, "tag": "canvas", "role": "grid",
                "kind": "canvas", "label": "Publication results", "alt": "", "href": "",
                "rect": {"x": 60, "y": 110, "width": 780, "height": 630}, "disabled": False,
                "selected": False, "position": {}, "visualRevision": "a1b2c3d4",
            },
            {
                "id": "surface-1", "nodeIndex": 48, "tag": "button", "role": "button",
                "kind": "control", "label": "Sort", "alt": "", "href": "",
                "rect": {"x": 24, "y": 20, "width": 48, "height": 32}, "disabled": False,
                "selected": False, "position": {}, "visualRevision": "",
            },
        ],
        "state": {"ready": "complete", "busy": 0, "live": [], "scroll": {"x": 0, "y": 0, "height": 900, "viewport": 900}},
        "selected": [],
        "scrollState": {"window_y": 0, "window_height": 900, "document_height": 900},
    }


class BrowserRegionTests(unittest.TestCase):
    def test_agent_uses_explicit_region_roles_without_filtering_options(self):
        self.assertIn("Antes de alterar configurações, escolha a região que permite esse efeito", BROWSER_AGENT_SYSTEM)
        self.assertIn("papel explícito de toolbar, menu ou navegação", BROWSER_AGENT_SYSTEM)
        self.assertIn("preserve todas as opções observadas e seus estados", BROWSER_AGENT_SYSTEM.lower())

    def test_control_and_region_collection_share_one_shadow_aware_query(self):
        collector = IsolatedChrome._interactive_elements_js()
        inspection = inspect.getsource(IsolatedChrome.inspect_page)

        self.assertIn("const deepQuery=selector=>", collector)
        self.assertIn("const collectInteractiveElements=()=>deepQuery(", collector)
        self.assertIn("const collectSemanticRegions=selector=>deepQuery(selector).filter(visible);", collector)
        self.assertIn("region_id: nearestRegionId(el)", inspection)
        self.assertIn("control_ids: elements.filter(item => item.region_id === id)", inspection)

    def test_dense_catalog_keeps_groups_controls_states_and_only_unique_surface_context(self):
        session = BrowserTaskSession(object())
        raw = publication_catalog_snapshot()

        snapshot = session._snapshot(copy.deepcopy(raw))
        compact = BrowserNavigationAgent._compact_snapshot(snapshot)

        self.assertEqual(len(compact["elements"]), 56)
        self.assertEqual(compact["elements"][3]["region_id"], "region-2")
        self.assertTrue(compact["elements"][3]["selected"])
        self.assertTrue(compact["elements"][47]["disabled"])
        self.assertEqual(compact["elements"][48]["region_id"], "region-3")
        self.assertTrue(compact["elements"][49]["selected"])
        self.assertTrue(compact["elements"][55]["disabled"])

        regions = {region["id"]: region for region in compact["regions"]}
        self.assertEqual(regions["region-1"]["label"], "")
        self.assertEqual(regions["region-1"]["child_region_ids"], ["region-2", "region-3"])
        self.assertEqual(regions["region-2"]["control_ids"], list(range(48)))
        self.assertEqual(regions["region-3"]["control_ids"], list(range(48, 56)))
        self.assertEqual(regions["region-2"]["rect"], {"x": 50, "y": 100, "width": 800, "height": 650})
        self.assertEqual(regions["region-3"]["role"], "toolbar")

        self.assertEqual([surface["id"] for surface in compact["surfaces"]], ["surface-0"])
        self.assertEqual(compact["surfaces"][0]["region_id"], "region-2")
        self.assertEqual(compact["surfaces"][0]["region_relation"], "geometry_containment")

        repeated = session._snapshot(copy.deepcopy(raw))
        self.assertEqual([region["id"] for region in repeated["regions"]], ["region-1", "region-2", "region-3"])

    def test_ambiguous_equal_area_region_does_not_claim_a_surface(self):
        rect = {"x": 0, "y": 0, "width": 100, "height": 100}
        regions = [{"id": "region-1", "rect": rect}, {"id": "region-2", "rect": dict(rect)}]

        self.assertIsNone(BrowserTaskSession._region_containing_rect(
            {"x": 20, "y": 20, "width": 10, "height": 10}, regions,
        ))


if __name__ == "__main__":
    unittest.main()
