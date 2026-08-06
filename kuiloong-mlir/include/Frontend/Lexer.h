
#ifndef _KUILOONG_LEXER_H_
#define _KUILOONG_LEXER_H_

#include "llvm/ADT/StringRef.h"

#include <cstdlib>
#include <memory>
#include <string>

#include "llvm/Support/raw_ostream.h"
#define DEBUG_LLVM(...) \
    do { \
        llvm::errs() << "[" << __FILE__ << ":" << __LINE__ << ":" << __FUNCTION__ << "] "; \
        llvm::errs().changeColor(llvm::raw_ostream::Colors::RED, true); \
        llvm::errs() << __VA_ARGS__; \
        llvm::errs().resetColor(); \
        llvm::errs() << "\n"; \
    } while(0)

namespace kuiloong {
extern std::vector<std::string> varNameVec;
extern std::vector<std::string> typeNameVec;
struct Location {
  std::shared_ptr<std::string> file; ///< filename.
  int line;                          ///< line number.
  int col;                           ///< column number.
};

enum Token : int {
  tok_semicolon = ';',
  tok_parenthese_open = '(',
  tok_parenthese_close = ')',
  tok_bracket_open = '{',
  tok_bracket_close = '}',
  tok_sbracket_open = '[',
  tok_sbracket_close = ']',
  tok_comma = ',',
  tok_eof = -1,

  tok_return = -2,
  tok_var = -3,
  tok_def = -4,

  tok_identifier = -5,
  tok_number = -6,
  tok_string = -7,
};

class Lexer {
public:
  Lexer(std::string filename)
      : lastLocation(
            {std::make_shared<std::string>(std::move(filename)), 0, 0}) {}
  virtual ~Lexer() = default;
  Token getCurToken() { return curTok; }
  
  Token peekToken() {
    if (hasPeeked)
      return peekedToken;
    peekedToken = getTok();
    hasPeeked = true;
    return peekedToken;
  }

  llvm::StringRef getStringVal() {
    assert(curTok == tok_string);
    return stringVal;
  }

  Token getNextToken() {
    if (hasPeeked) {
      hasPeeked = false;
      return curTok = peekedToken;
    }
    return curTok = getTok();
  }

  void consume(Token tok) {
    assert(tok == curTok && "consume Token mismatch expectation");
    getNextToken();
  }

  llvm::StringRef getId() {
    assert(curTok == tok_identifier);
    return identifierStr;
  }

  llvm::StringRef getIdIllegal() {
    return identifierStr;
  }

  double getValue() {
    assert(curTok == tok_number);
    return numVal;
  }

  Location getLastLocation() { return lastLocation; }

  int getLine() { return curLineNum; }

  int getCol() { return curCol; }

private:
  virtual llvm::StringRef readNextLine() = 0;
  Token peekedToken;
  bool hasPeeked = false;

  int getNextChar() {
    if (curLineBuffer.empty())
      return EOF;
    ++curCol;
    auto nextchar = curLineBuffer.front();
    curLineBuffer = curLineBuffer.drop_front();
    if (curLineBuffer.empty())
      curLineBuffer = readNextLine();
    if (nextchar == '\n') {
      ++curLineNum;
      curCol = 0;
      lastNestingLevel = currentNestingLevel; //  保存上一行的嵌套级别
      currentNestingLevel = 0;  //  清空当前行的嵌套级别
      nestingBreak = 0; //  当前行可能会跳出嵌套
    }
    return nextchar;
  }

  Token getTok() {
    int newLine = 0;
    while (isspace(lastChar)) {
      if (curLineBuffer.empty()) {
      } else {
        auto nextchar = curLineBuffer.front();
        if ((lastLocation.line < curLineNum) && ((nextchar == '\t') || (nextchar == ' ') || (nextchar == '\n'))) {
          currentNestingLevel ++;
          if (nextchar == '\n') {
            currentNestingLevel = lastNestingLevel;
            lastLineInvalid = lastLineInvalid;
          }
        }
        if ((lastChar == '\n') && (lastLineInvalid == 0)) {
          newLine = 1;
        }
      }
      lastChar = Token(getNextChar());
    }

    if (newLine) {
      lastTokenIsKeyword = 0;
      return tok_semicolon;
    }

    if ((currentNestingLevel < lastNestingLevel) && (nestingBreak == 0) && (lastLineInvalid == 0) && (lastChar != '#')) {
      nestingBreak = 1;
      lastTokenIsKeyword = 0;
      if (lastChar == EOF) {
        return tok_semicolon;
      }
      return tok_bracket_close;
    }
    if ((lastChar == EOF) && (fileEnd == 0)) {
      fileEnd = 1;
      lastTokenIsKeyword = 0;
      return tok_bracket_close;
    }

    lastLineInvalid = 0;

    lastLocation.line = curLineNum;
    lastLocation.col = curCol;

    if (isalpha(lastChar)) {
      int tempCol = getCol();
      Token tempChar = lastChar;
      if (lastTokenIsKeyword == 2) {
      } else {
        identifierStr = (char)lastChar;
      }
      while (isalnum((lastChar = Token(getNextChar()))) || lastChar == '_') {
        if (lastTokenIsKeyword == 2) {
        } else {
          identifierStr += (char)lastChar;
        }
      }

      if (identifierStr == "return") {
        lastTokenIsKeyword  = 1;
        return tok_return;
      }
      if (identifierStr == "def") {
        lastTokenIsKeyword  = 1;
        return tok_def;
      }

      if ((lastTokenIsKeyword == 0) && ((lastChar == '=') || (lastChar == ' '))) {
        lastTokenIsKeyword = 2;
        curCol = tempCol;
        lastChar = tempChar;
        varNameVec.emplace_back(identifierStr);
        return tok_var;
      }
      lastTokenIsKeyword = 0;
      return tok_identifier;
    }

    if (lastChar == '-') {
      isNegative = 1;
      lastChar = Token(getNextChar());
    }

    if (lastChar == '"') {
      stringVal.clear();
      // 读取下一个字符
      while (true) {
        lastChar = Token(getNextChar());
        if (lastChar == '"') {
          // 结束
          lastChar = Token(getNextChar());
          break;
        }
        if (lastChar == EOF || lastChar == '\n' || lastChar == '\r') {
          // 错误：字符串没闭合
          llvm::errs() << "Error: unterminated string literal\n";
          return tok_eof;
        }
        stringVal.push_back((char)lastChar);
      }
      typeNameVec.emplace_back(stringVal);
      lastTokenIsKeyword = 0;
      return tok_string;
    }


    if (isdigit(lastChar) || lastChar == '.') {
      std::string numStr;
      do {
        numStr += lastChar;
        lastChar = Token(getNextChar());
      } while (isdigit(lastChar) || lastChar == '.');

      numVal = strtod(numStr.c_str(), nullptr);
      if (isNegative) {
        numVal = -numVal;
      }
      lastTokenIsKeyword = 0;
      return tok_number;
    }
    isNegative = 0;

    if (lastChar == '#') {
      lastLineInvalid = 1;
      do {
        lastChar = Token(getNextChar());
      } while (lastChar != EOF && lastChar != '\n' && lastChar != '\r');

      if (lastChar != EOF)
        lastTokenIsKeyword = 0;
        return getTok();
    }
    
    if (lastChar == ':') {
      lastChar = Token(getNextChar());
      lastTokenIsKeyword = 0;
      return tok_bracket_open;
    }

    if (fileEnd) {
      fileEnd = 0;
      lastTokenIsKeyword = 0;
      return tok_eof;
    }

    Token thisChar = Token(lastChar);
    lastChar = Token(getNextChar());
    lastTokenIsKeyword = 0;
    return thisChar;
  }

  Token curTok = tok_eof;

  Location lastLocation;

  std::string identifierStr;

  double numVal = 0;

  Token lastChar = Token(' ');

  int lastLineInvalid = 1;

  int isNegative = 0;

  int fileEnd = 0;

  int lastTokenIsKeyword = 0;

  int currentNestingLevel = 0;

  int lastNestingLevel = 0;

  int nestingBreak = 0;

  int curLineNum = 0;

  int curCol = 0;

  std::string stringVal;

  llvm::StringRef curLineBuffer = "\n";
};

class LexerBuffer final : public Lexer {
public:
  LexerBuffer(const char *begin, const char *end, std::string filename)
      : Lexer(std::move(filename)), current(begin), end(end) {}

private:
  llvm::StringRef readNextLine() override {
    auto *begin = current;
    while (current <= end && *current && *current != '\n')
      ++current;
    if (current <= end && *current)
      ++current;
    llvm::StringRef result{begin, static_cast<size_t>(current - begin)};
    return result;
  }
  const char *current, *end;
};
} // namespace kuiloong

#endif // _KUILOONG_LEXER_H_
