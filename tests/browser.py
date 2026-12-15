import os
from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    browser = p.chromium.launch(
        executable_path=os.getenv("CHROME"), args=["--no-sandbox"]
    )
    tab = browser.new_page()
    errors = []
    tab.on("pageerror", lambda e: errors.append(str(e)))
    tab.on("response", lambda r: errors.append(r.url) if r.status >= 400 else None)
    for prefix, width in [("policy/", 1360), ("", 1360), ("policy/", 390), ("", 390)]:
        tab.set_viewport_size(dict(width=width, height=900))
        tab.goto("http://127.0.0.1:5050/" + prefix + "Overview")
        for name in [
            "Overview",
            "Prediction",
            "Models",
            "Factors",
            "Methodology",
            "Exploration",
        ]:
            tab.locator("nav a", has_text=name).click()
            tab.wait_for_load_state()
            if name == "Prediction":
                tab.click("#sample")
                tab.click("button:first-of-type")
                tab.wait_for_selector("meter", timeout=5000)
            tab.wait_for_timeout(300)
            assert (
                tab.locator(".plot").count() == tab.locator(".js-plotly-plot").count()
            ), errors
            assert tab.evaluate(
                "document.documentElement.scrollWidth<=innerWidth"
            ), name
            if width == 1360:
                tab.screenshot(
                    path="documentation/"
                    + ("Approval" if not prefix else "")
                    + name
                    + ".png",
                    full_page=True,
                )
            if name == "Prediction":
                tab.click("[type=reset]")
                assert not tab.locator("meter").count()
            print(width, name, flush=True)
    assert not errors, errors
