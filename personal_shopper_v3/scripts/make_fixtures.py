#!/usr/bin/env python3
"""Regenerate the saved sample pages in products/test/.

These pages stand in for the live web (design option "a"). Product names are
real products, but ASINs, URLs, prices and ratings are SAMPLE DATA invented for
testing; they are not live prices.

Amazon pages imitate Amazon's layout (#productTitle, .a-price .a-offscreen,
#feature-bullets). Retailer pages carry schema.org JSON-LD, which is what
Target/Walmart product pages publish.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "products" / "test"

AMAZON = [
    ("B0CJZMP7L1", "Stanley Quencher H2.0 FlowState Stainless Steel Vacuum Insulated Tumbler with Lid and Straw, 40 oz, Charcoal",
     "Stanley", "45.00", 4.8,
     ["Double-wall vacuum insulation keeps drinks cold for 11 hours", "FlowState 3-position lid with straw",
      "Comfort-grip handle; fits most car cup holders", "18/8 recycled stainless steel", "Dishwasher safe"]),
    ("B07FDJMC9Q", "Ninja AF101 Air Fryer, 4 Qt, Grey", "Ninja", "89.99", 4.7,
     ["4-quart ceramic-coated nonstick basket", "Wide temperature range 105F-400F",
      "Air fry, roast, reheat and dehydrate", "Dishwasher-safe parts"]),
    ("B00NHQFA1I", "LEGO Classic Large Creative Brick Box 10698 Building Toy Set", "LEGO", "47.99", 4.8,
     ["790 pieces in 33 colours", "Includes storage box", "For builders ages 4 and up"]),
    ("B0716XQ6R3", "Crayola Inspiration Art Case Coloring Set, 140 Pieces, Gift for Kids", "Crayola", "24.99", 4.8,
     ["64 crayons, 40 colored pencils, 20 markers", "Portable carrying case", "Non-toxic"]),
    ("B00Q7OAKQK", "Amazon Basics Lightweight Super Soft Easy Care Microfiber Bed Sheet Set, Queen, Bright White",
     "Amazon Basics", "24.49", 4.5,
     ["Includes flat sheet, fitted sheet and 2 pillowcases", "Fits mattresses up to 16 inches deep"]),
]

RETAILERS = {
    "target.com": [
        ("stanley-quencher-40oz-charcoal", "Stanley 40oz Quencher H2.0 FlowState Stainless Steel Tumbler - Charcoal",
         "Stanley", "35.00", 4.8, "Vacuum insulated tumbler with handle and straw lid, keeps drinks cold for hours.", "88765432"),
        ("simple-modern-40oz-trek", "Simple Modern 40oz Trek Tumbler with Handle and Straw Lid",
         "Simple Modern", "24.99", 4.7, "Insulated stainless steel tumbler with handle; fits cup holders.", "87654321"),
        ("owala-freesip-40oz", "Owala FreeSip 40oz Insulated Stainless Steel Water Bottle",
         "Owala", "37.99", 4.9, "Insulated stainless steel bottle with built-in straw and locking lid.", "86543210"),
        ("hydro-flask-32oz-wide-mouth", "Hydro Flask 32oz Wide Mouth Water Bottle with Flex Cap",
         "Hydro Flask", "44.95", 4.8, "Insulated stainless steel bottle, wide mouth, flex cap.", "85432109"),
        ("ninja-4qt-air-fryer-af101", "Ninja 4qt Air Fryer - AF101",
         "Ninja", "99.99", 4.7, "Air fry, roast, reheat and dehydrate. Nonstick basket.", "84321098"),
        ("instant-vortex-plus-6qt", "Instant Vortex Plus 6-Quart Air Fryer with ClearCook Window",
         "Instant", "79.99", 4.6, "6 quart air fryer with viewing window, 6 cooking programs.", "83210987"),
        ("lego-classic-large-10698", "LEGO Classic Large Creative Brick Box 10698 Building Toy Set",
         "LEGO", "47.99", 4.8, "790 piece creative building set with storage box.", "82109876"),
        ("lego-classic-medium-10696", "LEGO Classic Medium Creative Brick Box 10696 Building Toy Set",
         "LEGO", "28.99", 4.8, "484 piece creative building set with storage box.", "81098765"),
        ("crayola-140ct-inspiration-art-case", "Crayola 140ct Inspiration Art Case",
         "Crayola", "19.99", 4.8, "Crayons, colored pencils and markers in a portable case.", "80987654"),
    ],
    # Not approved by default: shows the site policy at work. `sites add walmart.com` to include it.
    "walmart.com": [
        ("stanley-quencher-40oz", "Stanley Quencher H2.0 FlowState Tumbler 40 oz Charcoal",
         "Stanley", "30.00", 4.7, "Vacuum insulated stainless steel tumbler with straw.", "512345678"),
        ("ninja-af101-4qt", "Ninja AF101 4 Quart Air Fryer, Grey",
         "Ninja", "84.99", 4.6, "Air fryer with nonstick basket.", "523456789"),
    ],
}


def amazon_html(asin, title, brand, price, rating, features):
    whole, frac = price.split(".")
    bullets = "\n".join(f'      <li><span class="a-list-item"> {f} </span></li>' for f in features)
    return f"""<!DOCTYPE html>
<html lang="en-us"><head><meta charset="utf-8">
<title>Amazon.com: {title}</title>
<link rel="canonical" href="https://www.amazon.com/dp/{asin}">
</head><body>
<!-- SAMPLE FIXTURE for Digital Shopper tests. Price is not live. -->
<div id="centerCol">
  <h1 id="title"><span id="productTitle" class="a-size-large"> {title} </span></h1>
  <a id="bylineInfo" href="#">Visit the {brand} Store</a>
  <span id="acrPopover" title="{rating} out of 5 stars"><span class="a-icon-alt">{rating} out of 5 stars</span></span>
  <div id="corePrice_feature_div">
    <span class="a-price"><span class="a-offscreen">${price}</span>
      <span aria-hidden="true"><span class="a-price-symbol">$</span><span class="a-price-whole">{whole}.</span><span class="a-price-fraction">{frac}</span></span>
    </span>
  </div>
  <div id="feature-bullets"><ul class="a-unordered-list">
{bullets}
  </ul></div>
</div>
</body></html>
"""


def retailer_html(domain, slug, title, brand, price, rating, desc, item_id):
    url = (f"https://www.target.com/p/{slug}/-/A-{item_id}" if domain == "target.com"
           else f"https://www.{domain}/ip/{slug}/{item_id}")
    ld = {"@context": "https://schema.org", "@type": "Product", "name": title, "brand": {"@type": "Brand", "name": brand},
          "description": desc, "sku": item_id,
          "aggregateRating": {"@type": "AggregateRating", "ratingValue": rating, "reviewCount": 1000},
          "offers": {"@type": "Offer", "price": price, "priceCurrency": "USD", "url": url,
                     "availability": "https://schema.org/InStock"}}
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>{title} : {domain}</title>
<link rel="canonical" href="{url}">
<script type="application/ld+json">{json.dumps(ld, indent=1)}</script>
</head><body>
<!-- SAMPLE FIXTURE for Digital Shopper tests. Price is not live. -->
<h1>{title}</h1><span class="price">${price}</span>
</body></html>
"""


def main():
    (ROOT / "amazon").mkdir(parents=True, exist_ok=True)
    for row in AMAZON:
        (ROOT / "amazon" / f"{row[0]}.html").write_text(amazon_html(*row), encoding="utf-8")
    for domain, rows in RETAILERS.items():
        d = ROOT / "retailers" / domain
        d.mkdir(parents=True, exist_ok=True)
        for row in rows:
            (d / f"{row[0]}.html").write_text(retailer_html(domain, *row), encoding="utf-8")
    print(f"wrote fixtures to {ROOT}")


if __name__ == "__main__":
    main()
