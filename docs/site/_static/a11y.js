// Names for the two sidebars of each documentation page, so that assistive technologies can tell
// the landmarks apart (axe-core "landmark-unique"): the site navigation on the left, the table of
// contents of the page on the right. The theme's templates give them none.
(function () {
  const label = (selector, name) => {
    const el = document.querySelector(selector);
    if (el && !el.hasAttribute("aria-label")) el.setAttribute("aria-label", name);
  };
  label("aside.sidebar-drawer", "Site and documentation navigation");
  label("aside.toc-drawer", "Contents of this page");
})();
