import backends

b = backends.load_backends()

print("placeholders:", b.demo_parts)
print("retrieve:", b.retrieve.__module__)
print("predictor:", type(b.predictor).__name__)
print("classify:", b.classify.__module__)
print("answer:", b.answer.__module__)