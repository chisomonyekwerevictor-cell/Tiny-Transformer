from config import VOCAB_SIZE as vocab_size

base_words = [
    "<PAD>",
    "<UNK>",
    "payment",
    "transfer",
    "deposit",
    "withdraw",
    "wallet",
    "balance",
    "invoice",
    "receipt",
    "settlement",
    "refund",
    "merchant",
    "customer",
    "bank",
    "branch",
    "account",
    "swift",
    "iban",
    "bic",
    "routing",
    "transaction",
    "china",
    "nigeria",
    "ghana",
    "kenya",
    "uk",
    "usa",
    "singapore",
    "uae",
    "usd",
    "eur",
    "gbp",
    "cny",
    "ngn",
    "kes",
    "ghs",
    "aed",
    "supplier",
    "Import",
    "export",
    "container",
    "shipping",
    "cargo",
    "factory",
    "goods",
    "warehouse",
    "company",
    "employee",
    "finance",
    "market",
    "sales",
    "profit",
    "revenue",
    "transformer",
    "attention",
    "token",
    "embedding",
    "query",
    "key",
    "value",
    "vector",
    "python",
    "numpy",
    "class",
    "function",
    "matrix",
    "model"

]

counter = 1

while len(base_words) < vocab_size:

    generated_word = f"word_{counter:03d}"
    base_words.append(generated_word)

    counter += 1

vocab = {
    word: idx
    for idx, word in enumerate(base_words)
}

id_to_word = {
    idx: word
    for word, idx in vocab.items()
}





