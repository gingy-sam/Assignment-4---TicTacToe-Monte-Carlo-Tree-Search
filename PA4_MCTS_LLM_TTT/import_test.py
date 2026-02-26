import sys
print('PYTHON', sys.executable)
try:
    import importlib
    importlib.import_module('src.prompts')
    importlib.import_module('src.llm_client')
    print('IMPORT_OK')
except Exception as e:
    print('IMPORT_FAIL', type(e).__name__, e)
