// index.html의 isImageEditRequest(text)를 그대로 뽑아 사진 편집·합성 라우팅을 검증한다.
// 실행: node aipt-web-ui/tests/test_is_image_edit_request.js
'use strict';
const fs = require('fs');
const path = require('path');

const htmlPath = path.join(__dirname, '..', 'index.html');
const html = fs.readFileSync(htmlPath, 'utf8');

function extractFunction(source, name) {
  const start = source.indexOf('function ' + name);
  if (start < 0) throw new Error(name + ' not found in index.html');
  let depth = 0, end = -1;
  for (let i = source.indexOf('{', start); i < source.length; i++) {
    const ch = source[i];
    if (ch === '{') depth++;
    else if (ch === '}') {
      depth--;
      if (depth === 0) { end = i + 1; break; }
    }
  }
  if (end < 0) throw new Error('unbalanced braces for ' + name);
  return source.slice(start, end);
}

const src = extractFunction(html, 'isImageEditRequest');
const isImageEditRequest = new Function(src + '\nreturn isImageEditRequest;')();

const MUST_TRUE = [
  // 작업 지시에 있던 필수 케이스
  ['사진 합성해줘', '기본 합성 요청'],
  ['합성해 달라', '띄어쓰기 합성 요청'],
  ['이거 고처줘', '오타 고처'],
  ['이거 고쳐줘', '고쳐'],
  ['로고 크루심으로 교체해줘', '교체 요청'],
  ['조이맥스 로고 뭐 자연스럽게 크루심으로 합성해줘', '질문 어구(뭐)가 섞인 합성 요청'],
  ['오토바이 배경 바꿔줘', '배경 바꾸기'],
  ['이거 바까줘', '오타 바까'],
  ['스티커 붙여줘', '붙여'],
  ['번호판 모자이크 해줘', '모자이크'],
  ['화질 좋게 해줘', '화질 개선'],
  ['사람 지워줘', '지우기'],
  ['튜닝해줘', '튜닝'],
  ['커스텀해줘', '커스텀'],
  ['어둡게 해줘', '어둡게'],
  ['누끼 따줘', '누끼'],
  ['swap the logo to Cruisym', '영어 swap'],
  ['fix this photo', '영어 fix'],
  ['blend these', '영어 blend'],
  // 구어체·오타·비슷한 변형
  ['사진 좀 고처달라', '고처달라'],
  ['사진 합성해달라', '합성해달라'],
  ['사진 합성해 달라고', '합성해 달라고'],
  ['이거 좀 다듬어 줘', '기존 예시 다듬어 줘'],
  ['배경 바꿔 줘', '기존 예시 배경 바꿔 줘'],
  ['사람 지워 줘', '기존 예시 사람 지워 줘'],
  ['로고 크루심으로 교체 좀', '교체 좀'],
  ['사진 편집해줘', '편집해줘'],
  ['사진 보정해줘', '보정해줘'],
  ['이 사진 만화로 만들어줘', '만화로 만들어줘'],
  ['이거 흑백으로 바꿔줘', '흑백으로 바꿔줘'],
  ['사진 색감 예쁘게 해줘', '색감 예쁘게'],
  ['이거 고쳐 줄 수 있어?', '고쳐 줄 수 있어?'],
  ['배경 바꾸고 싶어', '바꾸고 싶어'],
  ['로고 없애줘', '없애줘'],
  ['사진 합성 부탁해', '합성 부탁해'],
  ['이 사진에서 사람만 빼줘', '빼줘'],
  ['포토샵해줘', '포토샵해줘'],
  ['이거 리터치해줘', '리터치해줘'],
  ['사진 잘라줘', '잘라줘'],
  ['이 사진 반전해줘', '반전해줘'],
  ['이거 흐리게 해줘', '흐리게 해줘'],
  ['사진 고화질로 업스케일해줘', '업스케일해줘'],
  ['can you swap the logo to Cruisym?', '영어 can you swap'],
  ['please remove the background', '영어 please remove'],
  ['이 사진 배경만 지워줘', '배경만 지워줘'],
];

const MUST_FALSE = [
  // 작업 지시에 있던 필수 케이스
  ['이 사진 뭐야?', '단순 질문'],
  ['이 오토바이 모델 알려줘', '모델 질문'],
  ['글자 읽어줘', '글자 읽기'],
  ['사진 합성하는 방법 알려줘', '합성 방법 질문'],
  ['배경 어디야?', '배경 위치 질문'],
  ['이거 어때?', '감상 질문'],
  // 순수 질문·설명 요청
  ['이 사진 로고 뭐야?', '로고 질문'],
  ['이 오토바이 모델 뭐야?', '모델 질문 2'],
  ['이 사진 뭐가 문제야?', '문제 질문'],
  ['이 사진 설명해줘', '설명 요청'],
  ['이 사진 분석해줘', '분석 요청'],
  ['사진 속 글자 읽어줘', '글자 읽기 2'],
  ['사진 합성 어떻게 해?', '합성 방법 질문 2'],
  ['사진 합성하는 법 알려줘', '합성하는 법 질문'],
  ['포토샵으로 합성하는 방법 알려줘', '포토샵 방법 질문'],
  ['이 사진 화질 어때?', '화질 질문'],
  ['이 사진 배경 예뻐', '배경 감상'],
  ['이거 합성한 사진이야?', '합성 여부 질문'],
  ['이 사진에 뭐가 추가된 거야?', '추가 여부 질문'],
  ['how to swap the logo to Cruisym', '영어 how to 질문'],
  ['what is this photo?', '영어 단순 질문'],
  ['이거 모자이크 뭐야?', '모자이크 질문'],
  ['누끼가 뭐야?', '누끼 질문'],
  ['이 사진 색감 좋다', '색감 감상'],
  ['이 사진에 사람 몇 명 있어?', '사람 수 질문'],
  ['', '빈 문자열'],
];

let fail = 0, total = 0;
function run(list, expected) {
  for (const [text, label] of list) {
    total++;
    const got = !!isImageEditRequest(text);
    if (got !== expected) {
      fail++;
      console.log('  [FAIL] expected ' + expected + ' got ' + got + ' | ' + JSON.stringify(text) + ' (' + label + ')');
    }
  }
}

console.log('isImageEditRequest 테스트 (' + htmlPath + ')');
run(MUST_TRUE, true);
run(MUST_FALSE, false);
console.log((fail === 0 ? 'ALL PASSED' : 'FAILED') + ' ' + (total - fail) + '/' + total);
process.exit(fail === 0 ? 0 : 1);
