CXX ?= g++
CXXFLAGS ?= -O2 -Wall -Wextra -std=c++20 -I/opt/redpitaya/include
LDFLAGS ?= -L/opt/redpitaya/lib
LDLIBS ?= -lrp -pthread

TARGET := diamondlev_server
SOURCE := diamondlev_server.c

.PHONY: all clean run

all: $(TARGET)

$(TARGET): $(SOURCE)
	$(CXX) $(CXXFLAGS) -x c++ -o $@ $< $(LDFLAGS) $(LDLIBS)

run: $(TARGET)
	LD_LIBRARY_PATH=/opt/redpitaya/lib ./$(TARGET) 2222

clean:
	rm -f $(TARGET)
