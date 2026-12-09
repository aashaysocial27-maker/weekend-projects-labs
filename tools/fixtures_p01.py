"""Source text for Project 1's documents and questions. Run `python tools/gen_fixtures.py` to rebuild the PDFs.

Cartwheel is an invented online store. Five current policies, plus an old refund policy (v2) that the "stale
version" fault puts back into the index.
"""
DOCS = {
    ("REF", "3", "Cartwheel Refund Policy"): [
        ["1.1 Scope. This policy covers refunds for orders placed with Cartwheel online or in the Cartwheel app.",
         "1.2 Refund window. You can request a refund within 30 days of delivery for most items. Request it from "
         "Orders, then Return or refund, or by replying to your delivery email.",
         "1.3 Condition of items. Items must be unused and in their original packaging. Opened personal-care "
         "items such as razors and toothbrush heads cannot be refunded."],
        ["2.1 Refund timing. Once a refund is approved, the money is paid back to the original payment method "
         "within 5 business days.",
         "2.2 Double charges. If you were charged twice for one order, the duplicate charge is reversed within 3 "
         "business days, and you receive an email when the reversal is sent.",
         "2.3 Store credit. Instead of a refund you may choose store credit. Store credit is issued immediately "
         "and never expires."],
    ],
    ("SHP", "2", "Cartwheel Shipping Policy"): [
        ["1.1 Standard shipping. Standard shipping takes 3 to 5 business days. Shipping is free on orders over "
         "$50; below that it costs $4.99.",
         "1.2 Express delivery. Express delivery arrives the next business day for orders placed before 2 pm "
         "local time and costs $12.",
         "1.3 Where we ship. We ship within the United States, Canada and the United Kingdom only."],
        ["2.1 Lost parcels. Report a lost parcel within 14 days of the expected delivery date. We will reship the "
         "items or refund them, whichever you prefer.",
         "2.2 Address changes. The delivery address can be changed until the order is packed."],
    ],
    ("WAR", "1", "Cartwheel Warranty"): [
        ["1.1 Coverage. Cartwheel-brand appliances, including blenders, kettles and toasters, carry a 2-year "
         "warranty against manufacturing defects.",
         "1.2 Exclusions. The warranty does not cover accidental damage, misuse or normal wear such as dull "
         "blades.",
         "1.3 Making a claim. Send your order number and a photo of the fault. We repair or replace the appliance "
         "within 10 business days.",
         "1.4 Other brands. Products from other brands are covered by their manufacturer's warranty."],
    ],
    ("RTN", "1", "Cartwheel Return Exceptions"): [
        ["1.1 Final sale. Items marked final sale cannot be returned or refunded.",
         "1.2 Gift cards. Gift cards cannot be returned and are not refundable.",
         "1.3 Large furniture. Returning large furniture requires a pickup, which costs $49.",
         "1.4 Holiday returns. Items bought between November 15 and December 31 can be returned until January 31."],
    ],
    ("PRM", "1", "Cartwheel Price Match"): [
        ["1.1 Our own price drops. If Cartwheel lowers the price of an item within 14 days of your purchase, we "
         "refund the difference as store credit.",
         "1.2 Competitors. We do not match competitor prices.",
         "1.3 Flash sales. Flash sale prices are excluded from price matching."],
    ],
}

STALE = {
    ("REF", "2", "Cartwheel Refund Policy"): [
        ["1.1 Scope. This policy covers refunds for orders placed with Cartwheel online.",
         "1.2 Refund window. You can request a refund within 14 days of delivery."],
        ["2.1 Refund timing. How long a refund takes: after a refund is approved, refunds take up to 14 days to "
         "be paid.",
         "2.2 Double charges. Contact support about double charges."],
    ],
}

# gold: the passage IDs that answer the question. Empty gold = the documents cannot answer it.
QUESTIONS = [
    {"id": "q01", "question": "How long does a refund take once it is approved?", "gold": ["REF-v3-p2-2.1"],
     "expect": "5 business days"},
    {"id": "q02", "question": "I was charged twice for one order. When will the duplicate charge be reversed?",
     "gold": ["REF-v3-p2-2.2"], "expect": "3 business days"},
    {"id": "q03", "question": "How many days do I have to request a refund after delivery?",
     "gold": ["REF-v3-p1-1.2"], "expect": "30 days"},
    {"id": "q04", "question": "Is shipping free?", "gold": ["SHP-v2-p1-1.1"], "expect": "$50"},
    {"id": "q05", "question": "How fast is express delivery?", "gold": ["SHP-v2-p1-1.2"], "expect": "next business day"},
    {"id": "q06", "question": "What does the warranty on a Cartwheel blender cover?", "gold": ["WAR-v1-p1-1.1"],
     "expect": "manufacturing defects"},
    {"id": "q07", "question": "Can I return a gift card?", "gold": ["RTN-v1-p1-1.2"], "expect": "not refundable"},
    {"id": "q08", "question": "Will you match a competitor's lower price?", "gold": ["PRM-v1-p1-1.2"],
     "expect": "do not match"},
    {"id": "q09", "question": "Do you offer student discounts?", "gold": [], "expect": ""},
    {"id": "q10", "question": "Can I pay with cryptocurrency?", "gold": [], "expect": ""},
]
