import sys, unittest
sys.path.insert(0, "/workspace")
if __name__ == "__main__":
  loader = unittest.TestLoader()
  suite = loader.loadTestsFromName(sys.argv[1])
  result = unittest.TextTestRunner(verbosity=2).run(suite)
  sys.exit(0 if result.wasSuccessful() else 1)
