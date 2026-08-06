default: compile

compile:
	@bash ./scripts/standalone-build.sh 2>&1 | tee log/standalone-build.log

clean:
	@rm -rf *.ast *.mlir *.jit *.ll *.log

clean_build:
	@rm -rf build

clean_all: clean clean_build
	@rm -rf .tmp
