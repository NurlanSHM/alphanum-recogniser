.PHONY: app run verify clean

app:
	./build_app.sh

run: app
	open "build/CharNet Studio.app"

verify: app
	./verify_app.sh

clean:
	rm -rf build
