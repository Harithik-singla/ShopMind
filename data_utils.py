"""
src/data_utils.py

Data loading and preprocessing utilities for ShopMind.
Handles:
  - Loading the Bitext retail e-commerce dataset from HuggingFace
  - Mapping dataset intents to our 15 ShopMind intents
  - Building and saving the final intents.json
  - Loading the mock product database
  - Dataset statistics and sanity checks
"""

import json
import os
from collections import Counter
from pathlib import Path

import pandas as pd
from datasets import load_dataset, Dataset, DatasetDict


# ─── Intent Mapping ───────────────────────────────────────────────────────────
# Maps Bitext retail dataset intent labels → ShopMind intent labels
# Bitext has fine-grained intents; we group them into our 15 target intents.

INTENT_MAP = {
    # search / discovery
    "search_product":          "search_product",
    "check_payment_methods":   "get_help",
    "delivery_options":        "get_help",

    # filter intents — we synthesise these; Bitext doesn't have direct equivalents
    # so we keep them as separate classes augmented manually

    # product detail
    "check_cancellation_policy": "get_help",
    "check_refund_policy":        "return_item",

    # cart
    "place_order":             "place_order",

    # orders
    "track_order":             "track_order",
    "cancel_order":            "cancel_order",

    # support
    "get_refund":              "return_item",
    "contact_customer_service":"get_help",
    "contact_human_agent":     "get_help",
    "complaint":               "get_help",
    "review":                  "get_help",
    "newsletter_subscription": "get_help",
    "registration_problems":   "get_help",
    "payment_issue":           "get_help",
    "recover_password":        "get_help",
    "create_account":          "get_help",
    "delete_account":          "get_help",
    "edit_account":            "get_help",
    "switch_account":          "get_help",
    "set_up_shipping_address": "get_help",
    "check_invoice":           "get_help",
    "get_invoice":             "get_help",
}

# All 15 ShopMind intents
SHOPMIND_INTENTS = [
    "search_product",
    "filter_by_price",
    "filter_by_brand",
    "filter_by_category",
    "get_product_details",
    "compare_products",
    "check_availability",
    "add_to_cart",
    "remove_from_cart",
    "view_cart",
    "place_order",
    "track_order",
    "cancel_order",
    "return_item",
    "get_help",
]

INTENT_TO_ID = {intent: idx for idx, intent in enumerate(SHOPMIND_INTENTS)}
ID_TO_INTENT = {idx: intent for intent, idx in INTENT_TO_ID.items()}


# ─── Augmentation sentences ───────────────────────────────────────────────────
# Hand-written sentences for intents not well covered by Bitext.
# Each list has ~30 varied phrasings — enough for BERT fine-tuning.

AUGMENTED_INTENTS = {
    "filter_by_price": [
        "show me products under 500 rupees",
        "i want something below 1000",
        "find items cheaper than 2000",
        "what do you have above 5000",
        "anything between 1000 and 3000",
        "show budget options under 300",
        "i need shoes below 2000",
        "filter by price less than 1500",
        "products priced under 500",
        "show me affordable options below 1000",
        "anything under 200 rupees",
        "give me options between 500 and 1000",
        "need something within 5000 budget",
        "show cheap products under 100",
        "i have a budget of 2500",
        "what's available for under 750",
        "show me premium items above 10000",
        "filter results to under 1500 only",
        "looking for something in the 2000 to 4000 range",
        "price should not exceed 3000",
        "max budget is 800 rupees",
        "cheap laptops under 30000",
        "find me phones below 15000",
        "headphones under 2000 please",
        "shirts below 500",
        "watches between 1000 and 5000",
        "shoes costing less than 3000",
        "something economical under 200",
        "show all items below 1000",
        "got anything for less than 500",
    ],
    "filter_by_brand": [
        "show me only Nike products",
        "i want Samsung phones",
        "filter by brand Adidas",
        "any Puma shoes available",
        "show products from boAt",
        "only Levi's jeans please",
        "i prefer Fabindia kurtas",
        "show me Sony headphones",
        "what does OnePlus have",
        "need something from Woodland",
        "HP laptops only",
        "show me Philips appliances",
        "looking for Titan watches",
        "only show Zara clothing",
        "show Mamaearth skincare",
        "I want to see Decathlon products",
        "filter to only show Casio",
        "show me things from Prestige",
        "only Bata footwear",
        "what brands do you have for shoes",
        "show me Allen Solly shirts",
        "any H&M stuff available",
        "Wildcraft bags please",
        "show me IKEA furniture",
        "i trust only Havells",
        "show me all Manyavar items",
        "Lakme makeup products",
        "Himalaya skincare only",
        "Lego toys please",
        "give me Nivia sports gear",
    ],
    "filter_by_category": [
        "show me all shoes",
        "browse electronics",
        "what clothing do you have",
        "show me the bags section",
        "i want to see home appliances",
        "show beauty products",
        "what sports gear is available",
        "show furniture options",
        "browse the grocery section",
        "show me all toys",
        "what stationery do you have",
        "show gifts and hampers",
        "show all wearables",
        "browse the watches category",
        "show me kitchen appliances",
        "what laptops are available",
        "show running shoes",
        "browse formal wear",
        "show ethnic clothing",
        "what headphones do you have",
        "show all smartphones",
        "browse home care products",
        "show me casual shoes",
        "what backpacks are available",
        "show grooming products",
        "browse skincare section",
        "show all board games",
        "show me gym accessories",
        "browse innerwear section",
        "what luggage do you have",
    ],
    "get_product_details": [
        "tell me more about this product",
        "what are the specifications of this phone",
        "give me details about these shoes",
        "what material is this shirt made of",
        "what's the battery life of this laptop",
        "describe this product for me",
        "what sizes does this come in",
        "what colors are available for this item",
        "what are the features of this watch",
        "is this product waterproof",
        "what's the weight of this bag",
        "tell me the dimensions of this table",
        "what's the warranty on this appliance",
        "what processor does this laptop have",
        "does this headphone have noise cancellation",
        "what's the display size of this phone",
        "is this shirt machine washable",
        "what's the sole material of these shoes",
        "tell me about the product quality",
        "any more details about this item",
        "what's inside the box",
        "does it come with a charger",
        "what's the camera megapixel count",
        "how long does the battery last",
        "is this original or fake product",
        "product description please",
        "any customer reviews for this",
        "what's special about this product",
        "tell me the pros and cons",
        "is this good quality",
    ],
    "compare_products": [
        "compare Nike and Adidas shoes",
        "what's the difference between these two phones",
        "which is better Samsung or OnePlus",
        "compare these two laptops for me",
        "which headphone should i buy between these",
        "compare prices of these products",
        "which is more durable",
        "what are the differences between these two",
        "help me choose between these two options",
        "compare specifications of both phones",
        "which watch has better features",
        "compare the two bags",
        "which is the better buy",
        "help me decide between these",
        "what's the difference in quality",
        "compare both and tell me which to pick",
        "which one has better reviews",
        "tell me pros and cons of both",
        "comparison between product 1 and product 2",
        "which is cheaper and better",
        "side by side comparison please",
        "which brand is more reliable",
        "compare battery life of both",
        "which has more storage",
        "compare the two kurtas",
        "which backpack is sturdier",
        "compare camera quality of both phones",
        "which one is more value for money",
        "help me pick one of these two",
        "what makes one better than the other",
    ],
    "check_availability": [
        "is this product in stock",
        "do you have size 9 in these shoes",
        "is the blue color available",
        "when will this be back in stock",
        "is XL size available",
        "check if this is available in my city",
        "do you have this in black",
        "is this phone available right now",
        "can i get this today",
        "is size 32 available in these jeans",
        "stock available for this laptop",
        "can i order this now",
        "will this be restocked soon",
        "is this available for express delivery",
        "do you have 256GB variant in stock",
        "out of stock or available",
        "is this item available",
        "when will size M come back",
        "stock status for this product",
        "available or not",
        "can I still buy this",
        "is it deliverable to Punjab",
        "any stock left for this",
        "is this limited stock item still available",
        "check availability of this item",
        "do you ship this to my location",
        "is this currently available",
        "how many are left in stock",
        "availability of red color",
        "is the 128GB model available",
    ],
    "add_to_cart": [
        "add this to my cart",
        "i want to buy this",
        "put this in my bag",
        "add to cart please",
        "i'll take this one",
        "add the Nike shoes to cart",
        "put 2 of these in my cart",
        "add this shirt in size M",
        "i want to order this",
        "add this item",
        "buy this for me",
        "i want the black one add it to cart",
        "put this in my shopping bag",
        "add both items to cart",
        "yes add it",
        "i'll buy this",
        "add product to my basket",
        "cart this item",
        "i want to purchase this",
        "add the blue one please",
        "put this in my wishlist",
        "i want the XL size add it",
        "add the 256GB version to cart",
        "add this to my order",
        "buy 3 of these",
        "add 1 quantity",
        "i want this item added",
        "please add this to cart",
        "add the cheaper option",
        "yes i want to buy this",
    ],
    "remove_from_cart": [
        "remove this from my cart",
        "i don't want this anymore",
        "delete this item from cart",
        "take this out of my bag",
        "remove the Nike shoes",
        "i changed my mind remove it",
        "don't want this product",
        "remove from shopping cart",
        "delete this from my order",
        "take it out of cart",
        "i want to remove one item",
        "clear this from my basket",
        "remove the shirt from cart",
        "i don't need this anymore",
        "delete product from cart",
        "take out the headphones",
        "remove the laptop from order",
        "i want to cancel this item",
        "remove last added item",
        "don't buy this one",
        "take it off my list",
        "remove 1 quantity",
        "delete the watch",
        "remove the expensive option",
        "i'll skip this item",
        "take out the jeans please",
        "remove from my bag",
        "i changed my selection remove it",
        "delete this product",
        "remove it from my cart",
    ],
    "view_cart": [
        "show my cart",
        "what's in my bag",
        "view cart",
        "show my shopping basket",
        "what items have i added",
        "show me what i've selected",
        "display my cart",
        "what's in my order so far",
        "show cart contents",
        "what have i added to bag",
        "show my selected items",
        "view my shopping list",
        "what's my cart total",
        "how much is in my cart",
        "show all cart items",
        "display basket",
        "view my current order",
        "show me my bag",
        "what's my current total",
        "cart summary please",
        "review my order",
        "see my cart",
        "open my bag",
        "how many items in cart",
        "what did i add",
        "cart overview",
        "show items in my shopping cart",
        "i want to see my cart",
        "my bag contents",
        "display what i want to buy",
    ],
}


# ─── Core Functions ───────────────────────────────────────────────────────────

def load_bitext_dataset():
    """Load the Bitext retail e-commerce dataset from HuggingFace."""
    print("Loading Bitext retail e-commerce dataset...")
    dataset = load_dataset("bitext/Bitext-retail-ecommerce-llm-chatbot-training-dataset")
    print(f"  Loaded {len(dataset['train'])} training examples")
    print(f"  Columns: {dataset['train'].column_names}")
    return dataset


def map_bitext_to_shopmind(dataset):
    """
    Map Bitext intent labels to ShopMind intents.
    Returns a list of (text, intent_label) tuples.
    """
    mapped = []
    skipped = 0

    for example in dataset["train"]:
        bitext_intent = example.get("intent", "")
        shopmind_intent = INTENT_MAP.get(bitext_intent)

        if shopmind_intent is None:
            skipped += 1
            continue

        # Use 'instruction' column as input text
        text = example.get("instruction", "").strip()
        if text:
            mapped.append({"text": text, "intent": shopmind_intent, "label": INTENT_TO_ID[shopmind_intent]})

    print(f"  Mapped {len(mapped)} examples | Skipped {skipped} (unmapped intents)")
    return mapped


def add_augmented_examples(mapped_data):
    """Add hand-written augmentation sentences for underrepresented intents."""
    augmented = list(mapped_data)  # copy
    added = 0

    for intent, sentences in AUGMENTED_INTENTS.items():
        for text in sentences:
            augmented.append({
                "text": text,
                "intent": intent,
                "label": INTENT_TO_ID[intent],
                "source": "augmented"
            })
            added += 1

    print(f"  Added {added} augmented examples across {len(AUGMENTED_INTENTS)} intents")
    return augmented


def check_class_balance(data):
    """Print class distribution and warn about imbalanced intents."""
    counter = Counter(d["intent"] for d in data)
    print("\n📊 Intent distribution:")
    for intent in SHOPMIND_INTENTS:
        count = counter.get(intent, 0)
        bar = "█" * (count // 5)
        status = "✅" if count >= 30 else "⚠️ "
        print(f"  {status} {intent:<25} {count:>4}  {bar}")
    return counter


def build_hf_dataset(data):
    """Convert list of dicts to a HuggingFace DatasetDict with train/val/test splits."""
    df = pd.DataFrame(data)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # shuffle

    n = len(df)
    train_end = int(n * 0.80)
    val_end   = int(n * 0.90)

    train_df = df.iloc[:train_end]
    val_df   = df.iloc[train_end:val_end]
    test_df  = df.iloc[val_end:]

    dataset_dict = DatasetDict({
        "train":      Dataset.from_pandas(train_df.reset_index(drop=True)),
        "validation": Dataset.from_pandas(val_df.reset_index(drop=True)),
        "test":       Dataset.from_pandas(test_df.reset_index(drop=True)),
    })

    print(f"\n✅ Dataset splits:")
    print(f"  Train:      {len(train_df)}")
    print(f"  Validation: {len(val_df)}")
    print(f"  Test:       {len(test_df)}")
    return dataset_dict


def save_intents_json(data, path="data/intents.json"):
    """Save the processed dataset to disk as intents.json."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump({
            "intents": SHOPMIND_INTENTS,
            "intent_to_id": INTENT_TO_ID,
            "id_to_intent": {str(k): v for k, v in ID_TO_INTENT.items()},
            "data": data,
            "total_examples": len(data),
        }, f, indent=2)
    print(f"\n💾 Saved {len(data)} examples → {path}")


def load_products(path="data/products.json"):
    """Load the mock product database."""
    with open(path) as f:
        products = json.load(f)
    print(f"✅ Loaded {len(products)} products from {path}")
    return products


def validate_products(products):
    """Basic sanity check on the product database."""
    required_keys = {"id", "name", "brand", "category", "price", "rating", "in_stock"}
    issues = []
    for p in products:
        missing = required_keys - set(p.keys())
        if missing:
            issues.append(f"Product {p.get('id', '?')} missing keys: {missing}")
    if issues:
        print(f"⚠️  Product validation issues: {issues}")
    else:
        cats = Counter(p["category"] for p in products)
        print(f"  Categories: {dict(cats)}")
        in_stock = sum(1 for p in products if p["in_stock"])
        print(f"  In stock: {in_stock}/{len(products)}")
        prices = [p["price"] for p in products]
        print(f"  Price range: ₹{min(prices)} – ₹{max(prices)}")
    return len(issues) == 0


# ─── Main pipeline ────────────────────────────────────────────────────────────

def run_phase1_pipeline():
    """
    End-to-end Phase 1 data preparation pipeline.
    Run this from the project root:  python src/data_utils.py
    Or call run_phase1_pipeline() from the Colab notebook.
    """
    print("=" * 55)
    print("  ShopMind — Phase 1: Data Preparation Pipeline")
    print("=" * 55)

    # Step 1: Load Bitext dataset
    bitext = load_bitext_dataset()

    # Step 2: Map to ShopMind intents
    mapped_data = map_bitext_to_shopmind(bitext)

    # Step 3: Augment with hand-written examples
    full_data = add_augmented_examples(mapped_data)

    # Step 4: Check class balance
    check_class_balance(full_data)

    # Step 5: Build HuggingFace dataset splits
    hf_dataset = build_hf_dataset(full_data)

    # Step 6: Save intents.json
    save_intents_json(full_data, path="data/intents.json")

    # Step 7: Validate product database
    print("\n🛍️  Validating product database...")
    products = load_products("data/products.json")
    validate_products(products)

    print("\n🎉 Phase 1 complete! You're ready for Phase 2: Intent Classifier.")
    return hf_dataset


if __name__ == "__main__":
    run_phase1_pipeline()
